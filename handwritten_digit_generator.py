
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import torch
from torch import optim
from torch.utils.data import DataLoader
import torch.nn as nn
from torchvision import datasets, transforms
from torchvision.utils import make_grid
import sys
import os

# ─────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────
LATENT_DIM      = 100
IMAGE_SIZE      = 28 * 28
HIDDEN_DIM      = 256
BATCH_SIZE      = 128
EPOCHS          = 100
LR              = 0.0002
SAMPLE_INTERVAL = 10
OUTPUT_DIR      = 'gan_output'

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ─────────────────────────────────────────────────────────
# DEVICE
# ─────────────────────────────────────────────────────────
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}", flush=True)
print(f"PyTorch version: {torch.__version__}", flush=True)


# ─────────────────────────────────────────────────────────
# LOAD DATASET
# ─────────────────────────────────────────────────────────
def load_data():
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5])
    ])

    dataset = datasets.MNIST(
        root='./data',
        train=True,
        download=True,
        transform=transform
    )

    loader = DataLoader(dataset, batch_size=BATCH_SIZE,   # ✅ Fixed: was Batch_Size
                        shuffle=True, num_workers=0)
    print(f"Dataset loaded: {len(dataset):,} images | {len(loader):,} batches", flush=True)
    return loader


# ─────────────────────────────────────────────────────────
# GENERATOR MODEL
# ─────────────────────────────────────────────────────────
class Generator(nn.Module):
    def __init__(self, latent_dim, image_size, hidden_dim):
        super(Generator, self).__init__()
        self.model = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.LeakyReLU(0.2),
            nn.BatchNorm1d(hidden_dim),

            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.LeakyReLU(0.2),
            nn.BatchNorm1d(hidden_dim * 2),

            nn.Linear(hidden_dim * 2, hidden_dim * 4),
            nn.LeakyReLU(0.2),
            nn.BatchNorm1d(hidden_dim * 4),

            nn.Linear(hidden_dim * 4, image_size),
            nn.Tanh()
        )

    def forward(self, z):
        return self.model(z)


# ─────────────────────────────────────────────────────────
# DISCRIMINATOR MODEL
# ─────────────────────────────────────────────────────────
class Discriminator(nn.Module):
    def __init__(self, image_size, hidden_dim):
        super(Discriminator, self).__init__()
        self.model = nn.Sequential(
            nn.Linear(image_size, hidden_dim * 4),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),

            nn.Linear(hidden_dim * 4, hidden_dim * 2),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),

            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),

            nn.Linear(hidden_dim, 1),
            nn.Sigmoid()
        )

    def forward(self, img):
        return self.model(img)


# ─────────────────────────────────────────────────────────
# SAVE GENERATED IMAGES
# ─────────────────────────────────────────────────────────
def save_generated_images(generator, noise, epoch):
    generator.eval()
    with torch.no_grad():
        fake_images = generator(noise)
        fake_images = fake_images.detach().cpu()
        fake_images = fake_images.view(-1, 1, 28, 28)
        fake_images = (fake_images + 1) / 2

    grid    = make_grid(fake_images, nrow=8, normalize=False)  
    grid_np = grid.cpu().permute(1, 2, 0).squeeze().numpy()

    plt.figure(figsize=(10, 10))
    plt.imshow(grid_np, cmap='gray')
    plt.title(f'Generated Images — Epoch {epoch}', fontsize=14)
    plt.axis('off')
    path = os.path.join(OUTPUT_DIR, f'epoch_{epoch:03d}.png')
    plt.savefig(path, dpi=100, bbox_inches='tight')
    plt.close()
    print(f'  Saved generated images → {path}', flush=True)
    generator.train()


# ─────────────────────────────────────────────────────────
# PLOT LOSSES
# ─────────────────────────────────────────────────────────
def plot_losses(G_losses, D_losses, D_real_scores, D_fake_scores):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].plot(G_losses, label='Generator Loss',     color='#E05A2B', linewidth=2)
    axes[0].plot(D_losses, label='Discriminator Loss', color='#5B4FD8', linewidth=2)
    axes[0].set_title('Generator vs Discriminator Loss')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].legend()

    axes[1].plot(D_real_scores, label='D(real) → should stay ~0.9', color='#15803D', linewidth=2)
    axes[1].plot(D_fake_scores, label='D(fake) → should reach 0.5', color='#E05A2B', linewidth=2)
    axes[1].axhline(y=0.5, color='gray', linestyle='--', alpha=0.5, label='0.5 equilibrium')
    axes[1].set_title('Discriminator Scores over Training')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Average Score')
    axes[1].set_ylim(0, 1)
    axes[1].legend()

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, 'training_losses.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'Loss plot saved → {path}', flush=True)


# ─────────────────────────────────────────────────────────
# BEFORE VS AFTER
# ─────────────────────────────────────────────────────────
def plot_before_after(generator, fixed_noise):
    generator.eval()
    with torch.no_grad():
        trained_imgs = generator(fixed_noise).view(-1, 1, 28, 28)
        trained_imgs = (trained_imgs + 1) / 2

    untrained = Generator(LATENT_DIM, IMAGE_SIZE, HIDDEN_DIM).to(device)
    untrained.eval()
    with torch.no_grad():
        noise_imgs = untrained(fixed_noise).view(-1, 1, 28, 28)
        noise_imgs = (noise_imgs + 1) / 2

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    grid_before = make_grid(noise_imgs, nrow=8).cpu().permute(1, 2, 0).squeeze().numpy()
    axes[0].imshow(grid_before, cmap='gray')
    axes[0].set_title('Before Training\n(Pure noise)', fontsize=12)
    axes[0].axis('off')

    grid_after = make_grid(trained_imgs, nrow=8).cpu().permute(1, 2, 0).squeeze().numpy()
    axes[1].imshow(grid_after, cmap='gray')
    axes[1].set_title(f'After Training (Epoch {EPOCHS})\nLearned digits!', fontsize=12)
    axes[1].axis('off')

    plt.suptitle('GAN Progress — Before vs After', fontsize=14, fontweight='bold')
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, 'before_vs_after.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'Before/after plot saved → {path}', flush=True)


# ─────────────────────────────────────────────────────────
# TRAIN GAN
# ─────────────────────────────────────────────────────────
def train_gan():
    print('\n' + '=' * 60, flush=True)
    print('  GAN TRAINING — HANDWRITTEN DIGIT GENERATOR', flush=True)
    print('=' * 60, flush=True)

    data_loader   = load_data()
    generator     = Generator(LATENT_DIM, IMAGE_SIZE, HIDDEN_DIM).to(device)
    discriminator = Discriminator(IMAGE_SIZE, HIDDEN_DIM).to(device)

    print(f'Generator params:     {sum(p.numel() for p in generator.parameters()):,}', flush=True)
    print(f'Discriminator params: {sum(p.numel() for p in discriminator.parameters()):,}', flush=True)

    criterion   = nn.BCELoss()
    optimizer_G = optim.Adam(generator.parameters(),     lr=LR, betas=(0.5, 0.999))
    optimizer_D = optim.Adam(discriminator.parameters(), lr=LR, betas=(0.5, 0.999))

    fixed_noise = torch.randn(64, LATENT_DIM).to(device)
    save_generated_images(generator, fixed_noise, epoch=0)

    G_losses, D_losses           = [], []
    D_real_scores, D_fake_scores = [], []

    print('\nStarting training...\n', flush=True)

    for epoch in range(1, EPOCHS + 1):
        epoch_G_loss = 0.0
        epoch_D_loss = 0.0
        epoch_D_real = 0.0
        epoch_D_fake = 0.0

        generator.train()
        discriminator.train()

        for batch_idx, (real_images, _) in enumerate(data_loader):
            batch_size  = real_images.size(0)
            real_images = real_images.view(batch_size, -1).to(device)

            real_labels = torch.ones(batch_size, 1).to(device) * 0.9
            fake_labels = torch.zeros(batch_size, 1).to(device)

            # Train Discriminator
            optimizer_D.zero_grad()
            real_output = discriminator(real_images)
            d_loss_real = criterion(real_output, real_labels)
            noise       = torch.randn(batch_size, LATENT_DIM).to(device)
            fake_images = generator(noise).detach()
            fake_output = discriminator(fake_images)
            d_loss_fake = criterion(fake_output, fake_labels)
            d_loss      = d_loss_real + d_loss_fake
            d_loss.backward()
            optimizer_D.step()

            # Train Generator
            optimizer_G.zero_grad()
            noise       = torch.randn(batch_size, LATENT_DIM).to(device)
            fake_images = generator(noise)
            fake_output = discriminator(fake_images)
            g_loss      = criterion(fake_output, torch.ones(batch_size, 1).to(device))
            g_loss.backward()
            optimizer_G.step()

            epoch_G_loss += g_loss.item()
            epoch_D_loss += d_loss.item()
            epoch_D_real += real_output.mean().item()
            epoch_D_fake += fake_output.mean().item()

        avg_G      = epoch_G_loss / len(data_loader)
        avg_D      = epoch_D_loss / len(data_loader)
        avg_D_real = epoch_D_real / len(data_loader)
        avg_D_fake = epoch_D_fake / len(data_loader)

        G_losses.append(avg_G)
        D_losses.append(avg_D)
        D_real_scores.append(avg_D_real)
        D_fake_scores.append(avg_D_fake)

        print(f'Epoch [{epoch:3d}/{EPOCHS}] | '
              f'D Loss: {avg_D:.4f} | G Loss: {avg_G:.4f} | '
              f'D(real): {avg_D_real:.3f} | D(fake): {avg_D_fake:.3f}',
              flush=True)

        if epoch % SAMPLE_INTERVAL == 0:
            save_generated_images(generator, fixed_noise, epoch)

    print('\n✅ Training complete!', flush=True)

    torch.save(generator.state_dict(),
               os.path.join(OUTPUT_DIR, 'generator.pth'))
    torch.save(discriminator.state_dict(),
               os.path.join(OUTPUT_DIR, 'discriminator.pth'))
    print(f'Models saved to {OUTPUT_DIR}/', flush=True)

    plot_losses(G_losses, D_losses, D_real_scores, D_fake_scores)
    plot_before_after(generator, fixed_noise)

    print('\n' + '=' * 60, flush=True)
    print('  OUTPUT FILES', flush=True)
    print('=' * 60, flush=True)
    for f in sorted(os.listdir(OUTPUT_DIR)):
        print(f'  📄 {OUTPUT_DIR}/{f}', flush=True)

    return generator, discriminator, G_losses, D_losses


# ─────────────────────────────────────────────────────────
# GENERATE NEW IMAGES
# ─────────────────────────────────────────────────────────
def generate_new_images(model_path, n_images=30):
    print(f'\nLoading generator from {model_path}...', flush=True)

    generator = Generator(LATENT_DIM, IMAGE_SIZE, HIDDEN_DIM).to(device)
    generator.load_state_dict(torch.load(model_path, map_location=device))
    generator.eval()

    with torch.no_grad():
        noise     = torch.randn(n_images, LATENT_DIM).to(device)
        fake_imgs = generator(noise).view(-1, 1, 28, 28)
        fake_imgs = (fake_imgs + 1) / 2

    grid = make_grid(fake_imgs, nrow=10).cpu().permute(1, 2, 0).squeeze().numpy()
    plt.figure(figsize=(12, 4))
    plt.imshow(grid, cmap='gray')
    plt.title(f'{n_images} Freshly Generated Digits', fontsize=13)
    plt.axis('off')
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, 'fresh_generated.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'Fresh generated digits saved → {path}', flush=True)


# ─────────────────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────────────────
if __name__ == '__main__':
    try:
        generator, discriminator, G_losses, D_losses = train_gan()
        generate_new_images(
            model_path=os.path.join(OUTPUT_DIR, 'generator.pth'),
            n_images=30
        )
        print('\n🎉 All done! Check the gan_output/ folder for all saved images.', flush=True)

    except KeyboardInterrupt:
        print('\n⛔ Training interrupted by user.', flush=True)
        sys.exit(0)
    except Exception as e:
        print(f'\n❌ Error: {e}', flush=True)
        import traceback
        traceback.print_exc()
        sys.exit(1)