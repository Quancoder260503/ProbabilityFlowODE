import os, torchvision, torchvision.transforms as T
import torch_fidelity

out = "fid_stats/mnist_test_32"
os.makedirs(out, exist_ok = True)
ds = torchvision.datasets.MNIST("data", train = False, download = True, transform = T.Pad(2))
for i, (img, _) in enumerate(ds):
  img.save(os.path.join(out, f"{i}.png"))

m = torch_fidelity.calculate_metrics(
  input1 = out, input2 = "fid_stats/mnist_train_32",
  cuda = True, fid = True, kid = True, verbose = False,
)
print(m)