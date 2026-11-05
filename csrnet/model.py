import torch
import torch.nn as nn
from torchvision.models import vgg16, VGG16_Weights


class CSRNet(nn.Module):
    """
    Modern PyTorch implementation of CSRNet.

    CSRNet:
        VGG16 frontend
        +
        Dilated convolution backend
        +
        1x1 convolution density-map output
    """

    def __init__(self, load_vgg_weights=True):
        super(CSRNet, self).__init__()

        # ---------------------------------------------------------
        # CSRNet frontend
        # ---------------------------------------------------------
        self.frontend_feat = [
            64, 64, 'M',
            128, 128, 'M',
            256, 256, 256, 'M',
            512, 512, 512
        ]

        # ---------------------------------------------------------
        # CSRNet backend
        # ---------------------------------------------------------
        self.backend_feat = [
            512, 512, 512,
            256, 128, 64
        ]

        # Create frontend
        self.frontend = make_layers(
            self.frontend_feat,
            in_channels=3
        )

        # Create backend using dilated convolutions
        self.backend = make_layers(
            self.backend_feat,
            in_channels=512,
            dilation=True
        )

        # Final density-map prediction layer
        self.output_layer = nn.Conv2d(
            64,
            1,
            kernel_size=1
        )

        # Initialize CSRNet weights
        self._initialize_weights()

        # Load pretrained VGG16 weights into frontend
        if load_vgg_weights:
            self._load_vgg16_weights()

    def forward(self, x):
        """
        Input:
            x -> [B, 3, H, W]

        Output:
            density map -> [B, 1, H/8, W/8]
        """

        x = self.frontend(x)
        x = self.backend(x)
        x = self.output_layer(x)

        return x

    def _initialize_weights(self):
        """
        Initialize convolution layers.
        """

        for module in self.modules():

            if isinstance(module, nn.Conv2d):

                nn.init.normal_(
                    module.weight,
                    std=0.01
                )

                if module.bias is not None:
                    nn.init.constant_(
                        module.bias,
                        0
                    )

            elif isinstance(module, nn.BatchNorm2d):

                nn.init.constant_(
                    module.weight,
                    1
                )

                nn.init.constant_(
                    module.bias,
                    0
                )

    def _load_vgg16_weights(self):
        """
        Load pretrained VGG16 ImageNet weights
        into the CSRNet frontend.
        """

        print("Loading pretrained VGG16 weights...")

        vgg = vgg16(
            weights=VGG16_Weights.DEFAULT
        )

        vgg_features = vgg.features.state_dict()
        frontend_state = self.frontend.state_dict()

        # Copy matching VGG16 convolution weights
        vgg_keys = list(vgg_features.keys())
        frontend_keys = list(frontend_state.keys())

        vgg_index = 0

        for frontend_key in frontend_keys:

            # Skip pooling layers because they have no weights
            if frontend_state[frontend_key].ndimension() == 0:
                continue

            if vgg_index >= len(vgg_keys):
                break

            vgg_key = vgg_keys[vgg_index]

            if (
                frontend_state[frontend_key].shape
                == vgg_features[vgg_key].shape
            ):

                frontend_state[frontend_key].copy_(
                    vgg_features[vgg_key]
                )

                vgg_index += 1

        self.frontend.load_state_dict(frontend_state)

        print("VGG16 frontend weights loaded.")


def make_layers(
    cfg,
    in_channels=3,
    batch_norm=False,
    dilation=False
):
    """
    Build convolutional layers.

    dilation=False:
        Standard convolution

    dilation=True:
        Dilated convolution with dilation rate = 2
    """

    if dilation:
        dilation_rate = 2
    else:
        dilation_rate = 1

    layers = []

    for value in cfg:

        if value == 'M':

            layers.append(
                nn.MaxPool2d(
                    kernel_size=2,
                    stride=2
                )
            )

        else:

            conv2d = nn.Conv2d(
                in_channels,
                value,
                kernel_size=3,
                padding=dilation_rate,
                dilation=dilation_rate
            )

            if batch_norm:

                layers.extend([
                    conv2d,
                    nn.BatchNorm2d(value),
                    nn.ReLU(inplace=True)
                ])

            else:

                layers.extend([
                    conv2d,
                    nn.ReLU(inplace=True)
                ])

            in_channels = value

    return nn.Sequential(*layers)


if __name__ == "__main__":

    print("Testing CSRNet...")

    model = CSRNet(
        load_vgg_weights=False
    )

    print(model)

    # Dummy image
    dummy_input = torch.randn(
        1,
        3,
        256,
        256
    )

    with torch.no_grad():

        output = model(dummy_input)

    print()
    print("Input shape :", dummy_input.shape)
    print("Output shape:", output.shape)
    print("CSRNet model test successful.")