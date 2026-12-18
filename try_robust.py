from PIL import Image, ImageEnhance, ImageFilter
from check_bird import is_a_bird

jpg = 'images/bird/bird_01_woodpecker.jpg'
img = Image.open(jpg)
print(f'is_a_bird(jpg)={is_a_bird(jpg)}')
for light in [0.5, 0.3, 0.2, 0.1]:
    dark = ImageEnhance.Brightness(img).enhance(light)
    print(f'is_a_bird(dark)={light} is {is_a_bird(dark)}')
for blur_img in range(2, 20, 5):
    blur = img.filter(ImageFilter.GaussianBlur(blur_img))
    print(f'is_a_bird(blur)={blur_img} is {is_a_bird(blur)}')