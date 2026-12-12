import cv2
import matplotlib.pyplot as plt

from augmentation import create_blur, create_glare, create_low_light

image = cv2.imread("./dataset/raw/9.png")

if image is None:
    raise FileNotFoundError("Image not found!")

blur = create_blur(image)
low_light =  create_low_light(image)
glare = create_glare(image)

images = [
    ("Original", cv2.cvtColor(image, cv2.COLOR_BGR2RGB)),
    ("Blur", cv2.cvtColor(blur, cv2.COLOR_BGR2RGB)),
    ("Low Light", cv2.cvtColor(low_light, cv2.COLOR_BGR2RGB)),
    ("Glare", cv2.cvtColor(glare, cv2.COLOR_BGR2RGB))
]

plt.figure(figsize=(14, 5))

for i, (title, img) in enumerate(images):
    plt.subplot(1, 4, i + 1)
    plt.imshow(img)
    plt.title(title)
    plt.axis("off")

plt.tight_layout()
plt.show()