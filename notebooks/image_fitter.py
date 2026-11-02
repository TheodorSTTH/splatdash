from pathlib import Path

import torch
import torchvision
from torch import nn
from gsplat_pytorch import rasterize_gaussians_vectorized

device = "cpu"
image_size = 256
number_of_splats_on_side = 10
total_splats = number_of_splats_on_side**2



def render_2d(xy, log_scale, theta, color, opacity, H, W, background):
    # covariance = R S S^T R^T, built from a rotation angle and two axis lengths
    c, s = torch.cos(theta), torch.sin(theta)
    R = torch.stack([c, -s, s, c], dim=-1).reshape(-1, 2, 2)
    M = R @ torch.diag_embed(torch.exp(log_scale))
    inv = torch.linalg.inv(M @ M.mT)
    conics = torch.stack([inv[:, 0, 0], inv[:, 0, 1], inv[:, 1, 1]], dim=-1)

    depths = torch.zeros(len(xy))                 # no depth in 2D; draw order doesn't matter much
    radii = 3 * torch.exp(log_scale).amax(-1)     # 3 sigma, only used by the tiled version
    return rasterize_gaussians_vectorized(
        xy, depths, radii, conics,
        torch.sigmoid(color), torch.sigmoid(opacity), H, W, 16, background,
    )

def get_image(path):
    pool = nn.AvgPool2d(4)
    image = torchvision.io.read_image(path)[:3].float() / 255
    image = pool(image)
    return image.permute(1, 2, 0)

class Model(nn.Module):
    def __init__(self):
        super().__init__()
        coords = torch.linspace(0, 1, number_of_splats_on_side)
        ys, xs = torch.meshgrid(coords, coords, indexing="ij")
        means = torch.stack([xs, ys], dim=-1)
        self.means = nn.Parameter(means.reshape(-1, 2)*image_size)

        self.theta = nn.Parameter(torch.zeros(total_splats))
        self.colors = nn.Parameter(torch.randn((total_splats, 3)))
        self.opacities = nn.Parameter(torch.ones((total_splats,)))
        self.log_scales = nn.Parameter(torch.log(torch.rand((total_splats, 2))*(1/2)*image_size/number_of_splats_on_side))
    def forward(self):
        pred = render_2d(self.means, self.log_scales, self.theta, self.colors, self.opacities, image_size, image_size, torch.zeros(3))
        return pred

def train(model, y, loss_fn, optimizer):
    model.train()
    gs_image = model()
    loss = loss_fn(y, gs_image)
    loss.backward()
    optimizer.step()
    optimizer.zero_grad()
    print(f"loss: {loss:>7f}")

def main():
    print("Hello from splatdash!")
    torch.set_default_device(device)
    image = get_image(Path(__file__).parent / "image.png")
    model = Model()
    loss_fn = nn.L1Loss()
    optimizer = torch.optim.Adam([
        {
            "params": [model.means], # Means is expressed as pixels in our implementation so we need a higher lr
            "lr": 2
        },
        {
            "params": [model.theta, model.colors, model.opacities, model.log_scales],
            "lr": 0.01
        },
    ])

    epochs = 200
    for i in range(epochs):
        print(f"Epoch {i+1}\n-------------------------------")
        train(model, image, loss_fn, optimizer)
    print("Done!")

    torch.save(model.state_dict(), "model.pth")
    print("Saved PyTorch Model State to model.pth")


if __name__ == "__main__":
    main()