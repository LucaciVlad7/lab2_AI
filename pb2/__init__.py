import matplotlib
import matplotlib.pyplot as plt
matplotlib.use('Qt5Agg')
from PIL import Image, ImageFilter
import os


#2 pct 1
img_path=os.path.join('images','Turing.webp')

img = Image.open(img_path)

plt.imshow(img)
plt.title("Alan Turing")
plt.axis('off')#ascunde axele
plt.show()

#2 pct 2
folder_path = 'images'
target_size = (128, 128)

processed_images = []
titles = []
files = [f for f in os.listdir(folder_path) if f.lower().endswith(('.png', '.jpg', '.jpeg', '.webp'))]

for file_name in files:
    full_path = os.path.join(folder_path, file_name)
    try:
        img = Image.open(full_path).convert('RGB')

        img_resized = img.resize(target_size)

        processed_images.append(img_resized)
        titles.append(file_name)
    except Exception as e:
        print(f"Eroare la procesarea fișierului {file_name}: {e}")

num_images = len(processed_images)
cols=4
rows = (num_images + cols - 1) // cols

fig, axes = plt.subplots(rows, cols, figsize=(12, 3 * rows))
axes = axes.flatten() # transformam matricea de axe intr-o lista

for i in range(len(axes)):
    if i < num_images:
        axes[i].imshow(processed_images[i])
        axes[i].set_title(titles[i], fontsize=8)
    axes[i].axis('off')

plt.tight_layout()
plt.show()

#pb 2 pct 3
gray_images = [img.convert('L') for img in processed_images]
fig_gray, axes_gray = plt.subplots(rows, cols, figsize=(12, 3 * rows))
axes_gray = axes_gray.flatten()

for i in range(len(axes)):
    if i < num_images:
        axes_gray[i].imshow(gray_images[i], cmap='gray')
        axes_gray[i].set_title(titles[i], fontsize=8)
    axes_gray[i].axis('off')

plt.tight_layout()
plt.show()

#pb 2 pct 4
img_dir= 'images'
img_name='Turing.webp'
img_path=os.path.join(img_dir,img_name)

try:
    original_img=Image.open(img_path).convert('RGB')
    original_img_resize=original_img.resize(target_size)
    blurred_img=original_img_resize.filter(ImageFilter.GaussianBlur(radius=5))

    fig,axes=plt.subplots(1,2,figsize=(10,5))

    axes[0].imshow(original_img_resize)
    axes[0].set_title("Imagine Originală (128x128)", fontsize=10)
    axes[0].axis('off')

    axes[1].imshow(blurred_img)
    axes[1].set_title("Imagine Blură (Gaussian, radius=5)", fontsize=10)
    axes[1].axis('off')

    plt.tight_layout()
    plt.suptitle(f"Analiza Before-After pentru {img_name}", fontsize=14)
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.show()

except Exception as e:
    print(f"Eroare la procesarea imaginii {img_name}: {e}")

#pb 2 pct 5
img_dir = 'images'
img_name = 'Turing.webp'
img_path = os.path.join(img_dir, img_name)

try:
    original_img = Image.open(img_path).convert('RGB')
    original_img_resize = original_img.resize(target_size)
    img_edges = original_img_resize.filter(ImageFilter.FIND_EDGES)
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))

    axes[0].imshow(original_img_resize)
    axes[0].set_title("Imagine Originală (128x128)", fontsize=10)
    axes[0].axis('off')

    axes[1].imshow(img_edges)
    axes[1].set_title("Muchii Detectate (FIND_EDGES)", fontsize=10)
    axes[1].axis('off')

    plt.tight_layout(rect=[0, 0, 1, 0.90])
    plt.suptitle(f"Analiza Before-After: Detectare Muchii la {img_name}", fontsize=14)
    plt.show()

except Exception as e:
    print(f"Eroare la procesarea imaginii {img_name}: {e}")