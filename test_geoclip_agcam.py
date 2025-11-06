#!/usr/bin/env python3
"""
Test script for GeoCLIP AGCAM visualization
"""

import torch
import numpy as np
from geoclip import GeoCLIP
from geoclip_agcam import GeoCLIP_AGCAM
import matplotlib.pyplot as plt

def test_basic_functionality():
    """Test basic AGCAM functionality with GeoCLIP."""
    print("Loading GeoCLIP model...")
    model = GeoCLIP()
    model.eval()
    
    print("Creating AGCAM instance...")
    agcam = GeoCLIP_AGCAM(model)
    
    # Test image path
    image_path = "ChatGPTdai.png"
    
    print(f"Generating attention map for {image_path}...")
    
    try:
        # Generate CAM
        prediction_idx, cam, predicted_gps = agcam.generate_cam(image_path, top_k=1)
        
        print(f"✓ CAM generation successful!")
        print(f"  Predicted GPS: ({predicted_gps[0]:.6f}, {predicted_gps[1]:.6f})")
        print(f"  Prediction index: {prediction_idx}")
        print(f"  CAM shape: {cam.shape}")
        
        # Visualize
        print("Creating visualization...")
        overlay = agcam.visualize_cam(
            image_path, 
            cam, 
            predicted_gps, 
            save_path="test_attention_map.png"
        )
        
        print("✓ Visualization saved as 'test_attention_map.png'")
        
        return True
        
    except Exception as e:
        print(f"✗ Error: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    finally:
        agcam.cleanup()

def test_multiple_images():
    """Test AGCAM on multiple images if available."""
    import os
    
    model = GeoCLIP()
    model.eval()
    agcam = GeoCLIP_AGCAM(model)
    
    # Look for image files in current directory
    image_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
    image_files = []
    
    for file in os.listdir('.'):
        if any(file.lower().endswith(ext) for ext in image_extensions):
            image_files.append(file)
    
    print(f"Found {len(image_files)} image files: {image_files}")
    
    results = []
    
    for img_file in image_files[:3]:  # Test first 3 images
        try:
            print(f"\nProcessing {img_file}...")
            prediction_idx, cam, predicted_gps = agcam.generate_cam(img_file)
            
            results.append({
                'file': img_file,
                'gps': predicted_gps,
                'cam_shape': cam.shape
            })
            
            print(f"  GPS: ({predicted_gps[0]:.4f}, {predicted_gps[1]:.4f})")
            
        except Exception as e:
            print(f"  Error processing {img_file}: {e}")
    
    agcam.cleanup()
    return results

def test_target_gps():
    """Test AGCAM with specific target GPS coordinates."""
    model = GeoCLIP()
    model.eval()
    agcam = GeoCLIP_AGCAM(model)
    
    image_path = "ChatGPTdai.png"
    
    # Test with Tokyo coordinates as target
    tokyo_gps = (35.6762, 139.6503)
    
    try:
        print(f"Generating CAM for target GPS: {tokyo_gps}")
        prediction_idx, cam, predicted_gps = agcam.generate_cam(
            image_path, 
            target_gps=tokyo_gps
        )
        
        print(f"Target GPS: {tokyo_gps}")
        print(f"Predicted GPS: ({predicted_gps[0]:.6f}, {predicted_gps[1]:.6f})")
        
        # Visualize with target info
        agcam.visualize_cam(
            image_path, 
            cam, 
            predicted_gps,
            save_path="target_gps_attention_map.png"
        )
        
        print("✓ Target GPS test completed")
        return True
        
    except Exception as e:
        print(f"✗ Target GPS test failed: {e}")
        return False
    
    finally:
        agcam.cleanup()

def compare_predictions():
    """Compare normal GeoCLIP predictions with AGCAM results."""
    print("\n" + "="*50)
    print("COMPARING GEOCLIP vs AGCAM PREDICTIONS")
    print("="*50)
    
    # Normal GeoCLIP prediction
    model = GeoCLIP()
    image_path = "ChatGPTdai.png"
    
    print("Normal GeoCLIP prediction:")
    top_pred_gps, top_pred_prob = model.predict(image_path, top_k=5)
    
    for i in range(5):
        lat, lon = top_pred_gps[i]
        print(f"  {i+1}: ({lat:.6f}, {lon:.6f}) - prob: {top_pred_prob[i]:.6f}")
    
    # AGCAM prediction
    print("\nAGCAM prediction:")
    agcam = GeoCLIP_AGCAM(model)
    
    try:
        prediction_idx, cam, predicted_gps = agcam.generate_cam(image_path)
        print(f"  Predicted GPS: ({predicted_gps[0]:.6f}, {predicted_gps[1]:.6f})")
        print(f"  Prediction index: {prediction_idx}")
        
        # Check if they match
        normal_top = top_pred_gps[0]
        match = torch.allclose(normal_top, predicted_gps, atol=1e-5)
        print(f"  Predictions match: {match}")
        
    except Exception as e:
        print(f"  AGCAM error: {e}")
    
    finally:
        agcam.cleanup()

if __name__ == "__main__":
    print("GeoCLIP AGCAM Test Suite")
    print("="*30)
    
    # Run tests
    print("\n1. Testing basic functionality...")
    success1 = test_basic_functionality()
    
    print("\n2. Testing multiple images...")
    results = test_multiple_images()
    
    print("\n3. Testing target GPS...")
    success3 = test_target_gps()
    
    print("\n4. Comparing predictions...")
    compare_predictions()
    
    print("\n" + "="*30)
    print("Test Summary:")
    print(f"Basic functionality: {'✓' if success1 else '✗'}")
    print(f"Multiple images: {len(results)} processed")
    print(f"Target GPS: {'✓' if success3 else '✗'}")
    print("="*30)