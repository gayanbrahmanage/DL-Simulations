class parameters(object):
    def __init__(self, device):
        self.device = device
        self.num_epoch=20
        self.width=256
        self.height=256
        self.channels=3
        self.learning_rate=0.001
        self.batch_size=64
        self.output_path="output"
        self.colors = [
            (255, 0, 0),    # Blue
            (0, 255, 0),    # Green
            (0, 0, 255),    # Red
            (255, 255, 0),  # Cyan
            (255, 0, 255),  # Magenta
            (0, 255, 255),  # Yellow
            (128, 0, 128),  # Purple
            (255, 165, 0),  # Orange
            (0, 128, 128),  # Teal
            (128, 128, 128) # Gray
        ]

        self.save_dir="checkpoints"