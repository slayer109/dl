import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

dataset = torchvision.datasets.MNIST(root='./data', download=True, transform=transform)
loader = torch.utils.data.DataLoader(dataset, batch_size=128, shuffle=True)

class Generator(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(100, 256),
            nn.ReLU(),
            nn.Linear(256, 784),
            nn.Tanh()
        )

    def forward(self, z):
        return self.model(z).view(-1, 1, 28, 28)

class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Sequential(
            nn.Flatten(),
            nn.Linear(784, 256),
            nn.LeakyReLU(0.2),
            nn.Linear(256, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.model(x)

G, D = Generator(), Discriminator()

loss_fn = nn.BCELoss()
opt_G = optim.Adam(G.parameters(), lr=0.0002)
opt_D = optim.Adam(D.parameters(), lr=0.0002)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
G, D = G.to(device), D.to(device)

epochs = 3  

for epoch in range(epochs):
    for imgs, _ in loader:
        imgs = imgs.to(device)
        bs = imgs.size(0)

        real = torch.ones(bs,1,device=device)
        fake = torch.zeros(bs,1,device=device)

        z = torch.randn(bs,100,device=device)
        opt_D.zero_grad()
        d_loss = (loss_fn(D(imgs), real) +
                  loss_fn(D(G(z).detach()), fake)) / 2
        d_loss.backward()
        opt_D.step()

        z = torch.randn(bs,100,device=device)  
        opt_G.zero_grad()
        g_loss = loss_fn(D(G(z)), real)
        g_loss.backward()
        opt_G.step()

z = torch.randn(16,100).to(device)
imgs = G(z).detach().cpu()

grid = torchvision.utils.make_grid(imgs, nrow=4, normalize=True)
plt.imshow(grid.permute(1,2,0))
plt.title("Final Generated Images")
plt.axis('off')
plt.show()