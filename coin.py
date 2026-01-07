import numpy as np
import cv2

coin_img = cv2.imread("coin.png", cv2.IMREAD_UNCHANGED)

if coin_img is None:
    raise FileNotFoundError("coin.png not found")

coin_h, coin_w = coin_img.shape[:2]

def overlay_png(frame, png, x, y):
    h, w = png.shape[:2]

    # Clip if off-screen
    if x < 0 or y < 0 or x + w > frame.shape[1] or y + h > frame.shape[0]:
        return

    overlay = png[:, :, :3]
    alpha = png[:, :, 3] / 255.0

    for c in range(3):
        frame[y:y+h, x:x+w, c] = (
            alpha * overlay[:, :, c] +
            (1 - alpha) * frame[y:y+h, x:x+w, c]
        )

class Coin:
    def __init__(self, x, y):
        self.pos = np.array([x, y], dtype=float)
        self.vel = np.array([
            np.random.uniform(-2, 2),   # sideways
            np.random.uniform(-6, -3), # upward
        ])
        self.life = 60  # frames
        self.size = 32
        self.distance = 1

    def update(self):
        self.vel[1] += 0.3  # gravity
        self.pos += self.vel
        self.life -= 1
        self.distance += 1


    def draw(self, frame):
        x = int(self.pos[0] - self.size / 2)
        y = int(self.pos[1] - self.size / 2)

        resized = cv2.resize(coin_img, (self.size + int(self.distance / 4), self.size + int(self.distance / 4)))
        overlay_png(frame, resized, x, y)