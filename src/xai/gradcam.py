import torch
import torch.nn.functional as F
import numpy as np


class GradCAM3D:
    def __init__(self, model, target_layer):
        self.model = model
        self.model.eval()
        self.target_layer = target_layer

        self.activations = None
        self.gradients = None

        self._register_hooks()

    def _register_hooks(self):

        def forward_hook(module, inputs, output):
            self.activations = output.detach()

        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0].detach()

        self.forward_handle = self.target_layer.register_forward_hook(
            forward_hook
        )

        self.backward_handle = self.target_layer.register_full_backward_hook(
            backward_hook
        )

    def generate_cam(self, input_tensor, target_class=None):

        self.model.zero_grad(set_to_none=True)

        self.activations = None
        self.gradients = None

        with torch.enable_grad():

            output = self.model(input_tensor)

            if not isinstance(output, torch.Tensor):
                raise TypeError(
                    "Expected model output to be a Tensor."
                )

            # Default: calculate Grad-CAM from all output voxels
            if target_class is None:
                gradient = torch.ones_like(output)
            else:
                gradient = target_class.to(
                    device=output.device,
                    dtype=output.dtype
                )

                if gradient.shape != output.shape:
                    raise ValueError(
                        "target_class must have the same shape as model output."
                    )

            output.backward(
                gradient=gradient,
                retain_graph=False
            )

        if self.activations is None or self.gradients is None:
            raise RuntimeError(
                "Grad-CAM hooks did not capture activations or gradients."
            )

        # Global average pooling of gradients
        pooled_gradients = torch.mean(
            self.gradients,
            dim=(0, 2, 3, 4)
        )

        # Remove batch dimension
        activations = self.activations[0]

        # Weighted combination of feature maps
        weights = pooled_gradients.view(-1, 1, 1, 1)

        heatmap = torch.sum(
            activations * weights,
            dim=0
        )

        # ReLU
        heatmap = F.relu(heatmap)

        # Normalize safely
        max_value = heatmap.max()

        if max_value > 1e-8:
            heatmap = heatmap / max_value
        else:
            heatmap = torch.zeros_like(heatmap)

        cam = heatmap.detach().cpu().numpy()

        # Remove hooks after generating CAM
        self.forward_handle.remove()
        self.backward_handle.remove()

        return cam


def apply_gradcam(
    model,
    input_tensor,
    target_layer,
    resize_to=None
):

    gradcam = GradCAM3D(model, target_layer)

    try:
        cam = gradcam.generate_cam(input_tensor)

        # Default output dimensions match input spatial dimensions
        if resize_to is None:
            resize_to = tuple(input_tensor.shape[2:])

        # Convert CAM to a 5D tensor:
        # [Batch, Channel, Depth, Height, Width]
        cam_tensor = torch.as_tensor(
            cam,
            dtype=torch.float32
        ).unsqueeze(0).unsqueeze(0)

        # Proper 3D interpolation
        cam_resized = F.interpolate(
            cam_tensor,
            size=resize_to,
            mode="trilinear",
            align_corners=False
        )

        return cam_resized[0, 0].cpu().numpy()

    finally:
        # Ensure hooks are removed even if an error occurs
        if hasattr(gradcam, "forward_handle"):
            gradcam.forward_handle.remove()

        if hasattr(gradcam, "backward_handle"):
            gradcam.backward_handle.remove()
