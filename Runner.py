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
import glob


class Runner(object):
    def __init__(self, args): 
        self.args = args
        self.prepare_data()
        self.train()

    def get_optimizer(self, model_params): 
        if self.args.optimizer == 'Adam': 
            return optim.Adam(
                params       = model_params, 
                lr           = self.args.learning_rate, 
                weight_decay = self.args.weight_decay,
                betas        = self.args.betas, 
                amsgrad      = self.args.amsgrad, 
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
        if self.args.random_flip : 
            train_img_transformation = transforms.Compose([
                transforms.Resize(self.args.img_size),
                transforms.RandomHorizontalFlip(p = 0.5),
                transforms.ToTensor()
            ])
            test_img_transformation = transforms.Compose([
                transforms.Resize(self.args.img_size),
                transforms.ToTensor()
            ])
        else: 
            img_transformation = transforms.Compose([
                transforms.Resize(self.args.img_size), 
                transforms.ToTensor(), 
            ])
        
        if self.args.dataset == 'CIFAR10': 
            train_dataset = CIFAR10(
                root      = os.path.join(self.args.path, 'datasets', 'cifar10_train'), 
                train     = True, 
                download  = True, 
                transform = img_transformation, 
            )
            test_dataset  = CIFAR10(
                root      = os.path.join(self.args.path, 'datasets', 'cifar10_test'), 
                train     = False, 
                download  = True, 
                transform = img_transformation, 
            )
        elif self.args.dataset == 'MNIST':
            train_dataset = MNIST(
                root      = os.path.join(self.args.path, 'datasets', 'mnist_train'), 
                train     = True, 
                download  = True, 
                transform = train_img_transformation, 
            )
            test_dataset  = MNIST(
                root      = os.path.join(self.args.path, 'datasets', 'mnist_test'), 
                train     = False, 
                download  = True, 
                transform = test_img_transformation, 
            )
        else : 
            raise NotImplementedError('Dataset not supported')
        
        self.train_loader = DataLoader(
            dataset = train_dataset, 
            batch_size = self.args.batch_size, 
            shuffle = True, 
            pin_memory = True, 
            num_workers = self.args.num_workers
        )

        self.test_loader = DataLoader(
            dataset     = test_dataset, 
            batch_size  = self.args.batch_size,  
            pin_memory  = True, 
            num_workers = self.args.num_workers 
        )

    def train(self):
        tensorboard_path = os.path.join(self.args.path, 'tensorboard', self.args.doc)
        if os.path.exists(tensorboard_path): 
           shutil.rmtree(tensorboard_path)
        
        tensorboard_logger = tensorboardX.SummaryWriter(log_dir = tensorboard_path)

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


        optimizer = self.get_optimizer(model_params = self.model.parameters())

        ema_helper = EMAHelper(mu = self.args.ema_rate) 
        ema_helper.register(self.model)


        # For evaluation
        test_iter = iter(self.test_loader)
        
        start_epoch = 0
        step = 0

        if self.args.resume_training : 
            states = torch.load(os.path.join(self.args.path, 'checkpoint', f'{self.args.model_version}.pth'))
            self.model.load_state_dict(states[0])
            optimizer.load_state_dict(states[1])
            start_epoch = states[2]
            step        = states[3]
            ema_helper.load_state_dict(states[4])

        self.gaussian_diffusion = GaussianDiffusion(
            noise_schedule    = self.args.noise_scheduler, 
            model_mean_type   = self.args.model_mean_type, 
            model_var_type    = self.args.model_var_type, 
            loss_type         = self.args.loss_type, 
            rescale_timesteps = self.args.rescale_timesteps, 
        )

        for epoch in range(start_epoch, self.args.num_training_epochs): 
            for index, (img, _) in enumerate(self.train_loader): 
                step += 1 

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
                gaussian_noise = torch.randn_like(img)

                loss = self.gaussian_diffusion.training_losses(
                    model     = self.model, 
                    x_start   = img, 
                    timesteps = timestep,
                    noise     = gaussian_noise,  
                )['loss']

                optimizer.zero_grad() 
                loss.backward()

                if self.args.max_grad > 0 : 
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.args.max_grad)

                optimizer.step() 
                ema_helper.update(self.model)

                tensorboard_logger.add_scalar('loss', loss, global_step = step) 
                logging.info(f"step : {step}, loss : {loss.item()}")

                if step % 100 == 0:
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
                        )['loss']

                        tensorboard_logger.add_scalar('test_loss', test_loss, global_step = step)

                if step % self.args.snapshot_freq == 0:
                    states = [
                        self.model.state_dict(),
                        optimizer.state_dict(),
                        epoch, 
                        step, 
                        ema_helper.state_dict(), 
                    ]
                    torch.save(states, os.path.join(self.args.path, f'{self.args_model_version}_{step}.pth'))

    def sample_fid(self):
        img_id = len(glob.glob(f"{self.args.image_folder}/*"))
        num_samples = self.args.num_samples 
        num_rounds = (num_samples - img_id) // self.args.sampling_batch_size

        with torch.no_grad():
            for _ in tqdm.tqdm(range(num_rounds), desc = 'Generating img for FID evaluation'):
                batch_size = self.args.sampling_batch_size
                out = self.gaussian_diffusion.ddim_sample_loop(
                    model = self.args.model, 
                    shape = (batch_size, self.args.in_channels, self.args.image_size, self.args.image_size), 
                )
                out = self.inverse_data_transform(out)
                for i in range(batch_size):
                    img_id += 1 
                        
            
