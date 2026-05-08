import cv2
import numpy as np 
import tqdm 
import torch.nn.functional as F 
import logging 
import torch 
import os 
import shutil 
import tensorboardX
import torch.optim as optim
from torchvision.datasets import MNIST, CIFAR10, CIFAR100
import torchvision.transforms as transforms 
from torch.utils.data import DataLoader, Subset 
from torchvision.utils import save_image, make_grid 
from PIL import Image 
from Unet import Unet
from EMA import EMAHelper
from GaussianDiffusion import GaussianDiffusion
import matplotlib.animation as animation
import matplotlib.pyplot as plt 
import glob


class Runner(object):
    def __init__(self, args): 
        self.args = args    
        self.prepare_data()

        self.model = Unet(
            image_size                   = self.args.image_size, 
            in_channels                  = self.args.in_channels, 
            model_channels               = self.args.model_channels, 
            out_channels                 = self.args.out_channels,
            num_residual_blocks          = self.args.num_residual_blocks, 
            attention_resolutions        = self.args.attention_resolution, 
            diffusion_num_time_steps     = self.args.diffusion_num_time_steps, 
            dropout                      = self.args.dropout, 
            channel_mult                 = self.args.channel_mult, 
            conv_resample                = self.args.conv_resample,
            dims                         = self.args.dims, 
            num_classes                  = self.args.num_classes, 
            num_attention_heads          = self.args.num_attention_heads, 
            use_scale_shift_norm         = self.args.use_scale_shift_norm,
            residual_block_up_down       = self.args.residual_block_up_down, 
            embedding_to_model_dim_ratio = self.args.embedding_to_model_dim_ratio, 
        )

        print('=' * 40)
        print("TOTAL PARAMS:")
        print(sum(p.numel() for p in self.model.parameters() if p.requires_grad))

        self.model = self.model.to(self.args.device)
        self.optimizer = self.get_optimizer(model_params = self.model.parameters())
        
        print('=' * 40)
        print('LOAD EMA HELPER')
        self.ema_helper = EMAHelper(mu = self.args.ema_rate) 
        self.ema_helper.register(self.model)

        # For evaluation
        
        self.start_epoch = 0
        self.step = 0
        
        if self.args.resume_training : 
            states = torch.load(os.path.join(self.args.path, 'checkpoint', f'{self.args.model_version}.pth'))
            self.model.load_state_dict(states[0])
            self.optimizer.load_state_dict(states[1])
            self.start_epoch = states[2]
            self.step = states[3]
            self.ema_helper.load_state_dict(states[4])

        self.model = self.model.to(self.args.device)

        self.gaussian_diffusion = GaussianDiffusion(
            noise_schedule    = self.args.noise_scheduler, 
            model_mean_type   = self.args.model_mean_type, 
            model_var_type    = self.args.model_var_type, 
            loss_type         = self.args.loss_type, 
            rescale_timesteps = self.args.rescale_timesteps, 
            num_steps         = self.args.diffusion_num_time_steps,
        )


    def get_optimizer(self, model_params): 
        if self.args.optimizer == 'Adam': 
            return optim.Adam(
                params       = model_params, 
                lr           = self.args.learning_rate, 
                weight_decay = self.args.weight_decay,
                betas        = self.args.betas, 
            )
        
        elif self.args.optimizer == 'RMSProp': 
            return optim.RMSprop(
                params       = model_params, 
                lr           = self.args.learning_rate, 
                weight_decay = self.args.weight_decay, 
            )
        
        elif self.args.optimizer == 'SGD': 
            return optim.SGD(
                params       = model_params, 
                lr           = self.args.learning_rate, 
                weight_decay = self.args.weight_decay, 
            )
        else : 
            raise NotImplementedError('Optimizer not supported')
        
    def prepare_data(self):
        cifar_normalize  = transforms.Normalize(mean = [0.5, 0.5, 0.5], std = [0.5, 0.5, 0.5])
        mnist_normalize  = transforms.Normalize(mean = [0.5],           std = [0.5])

        def make_transforms(image_size, normalize, random_flip = False):
            base = [
                transforms.Resize((image_size, image_size)),
                transforms.ToTensor(),
                normalize,
            ]
            if random_flip:
                base.insert(1, transforms.RandomHorizontalFlip(p=0.5))
            return transforms.Compose(base)

        self.inverse_data_transform = transforms.Compose([
            transforms.Normalize(mean = [-1.0], std = [2.0]),
            transforms.Resize((self.args.image_size, self.args.image_size)),
            transforms.ToPILImage(),
        ])

        if self.args.dataset in ('CIFAR10', 'CIFAR100'):
            is_cifar100 = self.args.dataset == 'CIFAR100'
            DatasetClass = CIFAR100 if is_cifar100 else CIFAR10
            cifar_root   = os.path.join(self.args.path, 'datasets', 'cifar100' if is_cifar100 else 'cifar10')

            download_dataset = self.args.download
            if os.path.isdir(cifar_root) and os.listdir(cifar_root):
                download_dataset = False
            elif not self.args.download:
                raise RuntimeError(
                    f"{self.args.dataset} dataset directory '{cifar_root}' is missing or empty and download is disabled."
                )
            train_dataset = DatasetClass(
                root      = cifar_root,
                train     = True,
                download  = download_dataset,
                transform = make_transforms(self.args.image_size, cifar_normalize, self.args.random_flip),
            )
            test_dataset = DatasetClass(
                root      = cifar_root,
                train     = False,
                download  = download_dataset,
                transform = make_transforms(self.args.image_size, cifar_normalize),
            )
        elif self.args.dataset == 'MNIST':
            mnist_root = os.path.join(self.args.path, 'datasets', 'mnist')
            download_dataset = self.args.download
            if os.path.isdir(mnist_root) and os.listdir(mnist_root):
                download_dataset = False
            elif not self.args.download:
                raise RuntimeError(
                    f"MNIST dataset directory '{mnist_root}' is missing or empty and download is disabled."
                )
            train_dataset = MNIST(
                root      = mnist_root,
                train     = True,
                download  = download_dataset,
                transform = make_transforms(self.args.image_size, mnist_normalize, self.args.random_flip),
            )
            test_dataset = MNIST(
                root      = mnist_root,
                train     = False,
                download  = download_dataset,
                transform = make_transforms(self.args.image_size, mnist_normalize),
            )
        else:
            raise NotImplementedError('Dataset not supported')

        self.train_loader = DataLoader(
            dataset     = train_dataset,
            batch_size  = self.args.batch_size,
            shuffle     = True,
            pin_memory  = True,
            num_workers = self.args.num_workers,
        )
        self.test_loader = DataLoader(
            dataset     = test_dataset,
            batch_size  = self.args.batch_size,
            pin_memory  = True,
            num_workers = self.args.num_workers,
        )



    def train(self):
        tensorboard_path = os.path.join(self.args.path, 'tensorboard', self.args.doc)
        if os.path.exists(tensorboard_path): 
           shutil.rmtree(tensorboard_path)
        
        tensorboard_logger = tensorboardX.SummaryWriter(log_dir = tensorboard_path)


        test_iter = iter(self.test_loader)
        print('=' * 40)
        print("START TRAINING:")

        for epoch in range(self.start_epoch, self.args.num_training_epochs): 
            losses = [] 
            for index, (img, _) in enumerate(self.train_loader): 
                self.step += 1 

                self.model.train()

                batch_size = img.shape[0]
                img = img.to(self.args.device) 

                timestep = torch.randint(
                    low  = 0, 
                    high = self.args.diffusion_num_time_steps, 
                    size = (batch_size // 2 + 1, ), 
                )
                timestep = timestep.to(self.args.device)

                timestep = torch.cat([timestep, self.args.diffusion_num_time_steps - timestep - 1], dim = 0)[: batch_size]
                timestep = timestep.long()
                gaussian_noise = torch.randn_like(img).to(self.args.device)

                loss = self.gaussian_diffusion.training_losses(
                    model     = self.model, 
                    x_start   = img, 
                    timesteps = timestep,
                    noise     = gaussian_noise,  
                )['loss'].mean()

                losses.append(loss.item())
                loss.backward()

                if self.args.max_grad > 0 : 
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.args.max_grad)

                self.optimizer.step() 
                self.ema_helper.update(self.model)  

                tensorboard_logger.add_scalar('loss', loss.item(), global_step = self.step) 
                logging.info(f"step : {self.step}, loss : {loss.item()}")
        

                if self.step % 100 == 0:
                    self.model.eval()
                    test_img, _  = next(test_iter)

                    test_img = test_img.to(self.args.device) 

                    with torch.no_grad(): 
                        timestep = torch.cat([timestep, self.args.diffusion_num_time_steps - timestep - 1], dim = 0)[: batch_size]
                        gaussian_noise = torch.randn_like(img)

                        test_loss = self.gaussian_diffusion.training_losses(
                            model     = self.model, 
                            x_start   = img, 
                            timesteps = timestep,
                            noise     = gaussian_noise,  
                        )['loss'].mean()

                        tensorboard_logger.add_scalar('test_loss', test_loss, global_step = self.step)
                        print(f"step : {self.step}, test_loss : {test_loss.item()}")

                if self.step % self.args.snapshot_freq == 0:
                    states = [
                        self.model.state_dict(),
                        self.optimizer.state_dict(),
                        self.start_epoch, 
                        self.step, 
                        self.ema_helper.state_dict(), 
                    ]
                    torch.save(states, os.path.join(self.args.path, 'checkpoint',f'{self.args.model_version}.pth'))
                
            print(f"Epoch : {epoch}, step : {self.step}, Training Loss : {np.mean(losses)}")

    def sample_fid(self):
        os.makedirs(self.args.image_folder, exist_ok = True)
        img_id = 0
        num_samples = self.args.num_samples
        num_rounds = (num_samples - img_id) // self.args.sampling_batch_size

        with torch.no_grad():
            for _ in tqdm.tqdm(range(num_rounds), desc='Generating img for FID evaluation'):
                batch_size = self.args.sampling_batch_size
                out, denoising_out = self.gaussian_diffusion.ddpm_sample_loop(
                    model=self.model,
                    shape=(batch_size, self.args.in_channels, self.args.image_size, self.args.image_size),
                )
                out = out['sample'].cpu()

                for i in range(batch_size):
                    img = self.inverse_data_transform(out[i])

                    fig, ax = plt.subplots()
                    ax.axis('off')
                    frames = []

                    for t, sample in enumerate(denoising_out):
                        noise_img = self.inverse_data_transform(sample['sample'][i].cpu())
                        np_noise = np.array(noise_img)
                       
                        if np_noise.ndim == 3:
                            np_noise = np_noise.transpose(1, 2, 0)  

                       # np_noise = np.clip(np_noise, 0, 1)

                        artist = ax.imshow(np_noise, animated = True)
                        label  = ax.text(
                            0.5, -0.05, 
                            f"t = {len(denoising_out) - t - 1}",
                            transform = ax.transAxes, 
                            ha = 'center', 
                            color = 'gray'
                        )
                        frames.append([artist, label])

                    animate = animation.ArtistAnimation(
                        fig,
                        frames,
                        interval = 50,
                        blit = True,
                        repeat_delay = 1000
                    )
                    animate.save(
                        os.path.join(self.args.image_folder, f'diffusion_{img_id}.gif'),
                        writer = 'pillow'
                    )
                    plt.close(fig)  


                    np_img = np.array(img)
                    if np_img.ndim == 3 and np_img.shape[2] == 3:
                        np_img = cv2.cvtColor(np_img, cv2.COLOR_RGB2BGR)
                    cv2.imwrite(os.path.join(self.args.image_folder, f'{img_id}.png'), np_img)
                    img_id += 1
    