import torch
import numpy as np
from einops.layers.torch import Reduce, Rearrange
from PIL import Image
import matplotlib.pyplot as plt
import cv2
from geoclip import GeoCLIP

class GeoCLIP_AGCAM:
    """AGCAM implementation adapted for GeoCLIP model."""
    
    def __init__(self, model, attention_matrix_layer='attn_drop', attention_grad_layer='attn_drop', 
                 head_fusion='sum', layer_fusion='sum'):
        """
        Args:
            model (GeoCLIP): the GeoCLIP model to be explained
            attention_matrix_layer (str): layer name to hook for attention matrices
            attention_grad_layer (str): layer name to hook for gradients
            head_fusion (str): type of head-wise aggregation (default: 'sum')
            layer_fusion (str): type of layer-wise aggregation (default: 'sum')
        """
        self.model = model
        self.head_fusion = head_fusion
        self.layer_fusion = layer_fusion
        self.attn_matrix = []
        self.grad_attn = []
        self.hooks = []
        
        # Register hooks on CLIP vision transformer layers
        clip_vision = self.model.image_encoder.CLIP.vision_model
        
        for layer_idx, layer in enumerate(clip_vision.encoder.layers):
            # Hook attention weights (after softmax)
            hook_forward = layer.self_attn.register_forward_hook(self.get_attn_matrix)
            hook_backward = layer.self_attn.register_full_backward_hook(self.get_grad_attn)
            self.hooks.extend([hook_forward, hook_backward])
    
    def get_attn_matrix(self, module, input, output):
        """Extract attention matrices from CLIP self-attention layers."""
        # CLIP returns (hidden_states, attention_weights)
        if len(output) > 1 and output[1] is not None:
            attn_weights = output[1]  # shape: [batch, num_heads, seq_len, seq_len]
            # Extract CLS token attention (first row)
            self.attn_matrix.append(attn_weights[:, :, 0:1, :])
    
    def get_grad_attn(self, module, grad_input, grad_output):
        """Extract gradients from attention layers."""
        # Get gradients from attention weights
        if hasattr(module, 'attention_weights') and module.attention_weights is not None:
            if module.attention_weights.grad is not None:
                self.grad_attn.append(module.attention_weights.grad[:, :, 0:1, :])
    
    def generate_cam(self, image_path, target_gps=None, top_k=1):
        """
        Generate attention map for GeoCLIP prediction.
        
        Args:
            image_path (str): Path to input image
            target_gps (tuple): Target GPS coordinates (lat, lon) for specific location
            top_k (int): Use top-k prediction for CAM generation
            
        Returns:
            prediction: Model prediction
            cam: Attention map
            gps_coords: Predicted GPS coordinates
        """
        self.attn_matrix = []
        self.grad_attn = []
        
        # Load and preprocess image
        image = Image.open(image_path)
        processed_image = self.model.image_encoder.preprocess_image(image)
        processed_image = processed_image.to(self.model.device)
        
        # Enable gradients for CLIP parameters temporarily
        for param in self.model.image_encoder.CLIP.parameters():
            param.requires_grad = True
        
        self.model.zero_grad()
        
        # Get GPS gallery
        gps_gallery = self.model.gps_gallery.to(self.model.device)
        
        # Forward pass through GeoCLIP
        logits_per_image = self.model.forward(processed_image, gps_gallery)
        probs_per_image = logits_per_image.softmax(dim=-1)
        
        # Get top prediction
        top_pred = torch.topk(probs_per_image, top_k, dim=1)
        prediction_idx = top_pred.indices[0][0]
        predicted_gps = self.model.gps_gallery[prediction_idx]
        
        # Backward pass on the top prediction
        if target_gps is not None:
            # Find closest GPS in gallery to target
            target_tensor = torch.tensor(target_gps, device=self.model.device).unsqueeze(0)
            distances = torch.norm(gps_gallery - target_tensor, dim=1)
            target_idx = torch.argmin(distances)
            loss = logits_per_image[0, target_idx]
        else:
            loss = logits_per_image[0, prediction_idx]
        
        loss.backward()
        
        # Restore frozen state
        for param in self.model.image_encoder.CLIP.parameters():
            param.requires_grad = False
        
        if not self.attn_matrix:
            print("Warning: No attention matrices captured. Using alternative method.")
            return self.generate_cam_alternative(image_path, target_gps, top_k)
        
        # Process attention matrices
        b, h, n, d = self.attn_matrix[0].shape
        patch_size = int((d - 1) ** 0.5)  # Subtract 1 for CLS token
        
        # Combine attention matrices from all layers
        self.attn_matrix.reverse()
        self.grad_attn.reverse()
        
        attn = torch.cat(self.attn_matrix, dim=0)
        
        if self.grad_attn:
            gradient = torch.cat(self.grad_attn, dim=0)
            gradient = torch.nn.functional.relu(gradient)
        else:
            # If no gradients, use attention weights directly
            gradient = torch.ones_like(attn)
        
        attn = torch.sigmoid(attn)
        mask = gradient * attn
        
        # Remove CLS token and aggregate
        mask = mask[:, :, :, 1:].unsqueeze(0)  # Remove CLS token
        mask = Reduce('b l h z p -> b l z p', reduction=self.head_fusion)(mask)
        mask = Reduce('b l z p -> b z p', reduction=self.layer_fusion)(mask)
        mask = Rearrange('b z (h w) -> b z h w', h=patch_size, w=patch_size)(mask)
        
        return prediction_idx, mask, predicted_gps
    
    def generate_cam_alternative(self, image_path, target_gps=None, top_k=1):
        """Alternative CAM generation using gradient-based approach."""
        image = Image.open(image_path)
        processed_image = self.model.image_encoder.preprocess_image(image)
        processed_image = processed_image.to(self.model.device)
        processed_image.requires_grad_(True)
        
        self.model.zero_grad()
        
        gps_gallery = self.model.gps_gallery.to(self.model.device)
        logits_per_image = self.model.forward(processed_image, gps_gallery)
        probs_per_image = logits_per_image.softmax(dim=-1)
        
        top_pred = torch.topk(probs_per_image, top_k, dim=1)
        prediction_idx = top_pred.indices[0][0]
        predicted_gps = self.model.gps_gallery[prediction_idx]
        
        if target_gps is not None:
            target_tensor = torch.tensor(target_gps, device=self.model.device).unsqueeze(0)
            distances = torch.norm(gps_gallery - target_tensor, dim=1)
            target_idx = torch.argmin(distances)
            loss = logits_per_image[0, target_idx]
        else:
            loss = logits_per_image[0, prediction_idx]
        
        loss.backward()
        
        # Get gradients with respect to input
        gradients = processed_image.grad.data
        
        # Create simple gradient-based CAM
        cam = torch.mean(torch.abs(gradients), dim=1, keepdim=True)
        cam = torch.nn.functional.interpolate(cam, size=(14, 14), mode='bilinear', align_corners=False)
        
        return prediction_idx, cam, predicted_gps
    
    def visualize_cam(self, image_path, cam, predicted_gps, save_path=None):
        """Visualize the attention map overlaid on the original image."""
        # Load original image
        image = Image.open(image_path)
        image_np = np.array(image)
        
        # Process CAM
        cam_np = cam.squeeze().cpu().detach().numpy()
        if len(cam_np.shape) > 2:
            cam_np = cam_np[0]  # Take first channel if multiple
        
        # Normalize CAM
        cam_np = (cam_np - cam_np.min()) / (cam_np.max() - cam_np.min() + 1e-8)
        
        # Resize CAM to match image size
        cam_resized = cv2.resize(cam_np, (image_np.shape[1], image_np.shape[0]))
        
        # Create heatmap
        heatmap = cv2.applyColorMap(np.uint8(255 * cam_resized), cv2.COLORMAP_JET)
        heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
        
        # Overlay heatmap on original image
        overlay = 0.6 * image_np + 0.4 * heatmap
        overlay = np.clip(overlay, 0, 255).astype(np.uint8)
        
        # Create visualization
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        axes[0].imshow(image_np)
        axes[0].set_title('Original Image')
        axes[0].axis('off')
        
        axes[1].imshow(cam_resized, cmap='jet')
        axes[1].set_title('Attention Map')
        axes[1].axis('off')
        
        axes[2].imshow(overlay)
        axes[2].set_title(f'Overlay\nPredicted GPS: ({predicted_gps[0]:.4f}, {predicted_gps[1]:.4f})')
        axes[2].axis('off')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
        
        return overlay
    
    def cleanup(self):
        """Remove all registered hooks."""
        for hook in self.hooks:
            hook.remove()


def demo_geoclip_agcam():
    """Demo function to show how to use GeoCLIP_AGCAM."""
    # Load GeoCLIP model
    model = GeoCLIP()
    model.eval()
    
    # Create AGCAM instance
    agcam = GeoCLIP_AGCAM(model)
    
    # Generate CAM for an image
    image_path = "ChatGPTdai.png"
    
    try:
        prediction_idx, cam, predicted_gps = agcam.generate_cam(image_path)
        
        print(f"Predicted GPS: ({predicted_gps[0]:.6f}, {predicted_gps[1]:.6f})")
        print(f"Prediction index: {prediction_idx}")
        
        # Visualize results
        overlay = agcam.visualize_cam(image_path, cam, predicted_gps, 
                                    save_path="geoclip_attention_map.png")
        
    except Exception as e:
        print(f"Error during CAM generation: {e}")
    
    finally:
        # Clean up hooks
        agcam.cleanup()


if __name__ == "__main__":
    demo_geoclip_agcam()