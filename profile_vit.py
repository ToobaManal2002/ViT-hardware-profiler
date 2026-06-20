import torch
import torchvision
import torchvision.transforms as transforms
import torch.nn as nn

def profile_attention_layer():
    print("="*60)
    print("Step 1: Initializing Vision Transformer Baselines")
    print("="*60)
    
    # 1. Load a lightweight pre-trained ViT model
    # We use a standard ViT with 16x16 patch size
    model = torchvision.models.vit_b_16(weights=torchvision.models.ViT_B_16_Weights.DEFAULT)
    model.eval() # Set to evaluation mode
    
    # 2. Simulate a single dummy image input (Batch size=1, 3 channels, 224x224 resolution)
    dummy_input = torch.randn(1, 3, 224, 224)
    print(f"Input Image Shape: {dummy_input.shape} (Batch, Channels, Height, Width)")
    
    # 3. Step inside the patch embedding layer manually to show structural scaling
    # ViT-B/16 processes 224x224 images into (224/16)*(224/16) = 14x14 = 196 tokens.
    # Adding 1 class token results in 197 tokens total. Each token has 768 features.
    print("\n" + "="*60)
    print("Step 2: Tracking Mathematical Dimensions for Hardware Mapping")
    print("="*60)
    
    # Extracting features from the first encoder block's Attention layer
    # Token Dimension scale: [Sequence_Length (197), Embedding_Dim (768)]
    print(f"Expected HW System Matrix Dimension: 197 Tokens x 768 Features")
    
    # 4. Generate a dummy intermediate Attention Input tensor (Query/Key base)
    # This simulates what enters the MHSA core
    sample_layer_input = torch.randn(197, 768)
    
    # 5. Exporting Text Vectors for your future RTL/HLS Testbench
    # This bridges the gap between software and hardware verification
    print("\n" + "="*60)
    print("Step 3: Exporting Golden Reference Data for RTL Testbenches")
    print("="*60)
    
    # Save a small subset of the tensor in a flat format for Verilog $readmemh/$readmemb
    # We will save the first token's features quantized to pseudo fixed-point scale
    sim_fixed_point = (sample_layer_input[0, :64] * 128).to(torch.int8) 
    
    with open("input_token_hex.txt", "w") as f:
        for val in sim_fixed_point:
            # Format as 2-digit hex values for clean hardware RAM loading
            f.write(f"{val.item() & 0xff:02x}\n")
            
    print("Success! Generated 'input_token_hex.txt' containing 64 fixed-point test vectors.")
    print("Use this file in Vivado simulator to verify your upcoming PL design hardware blocks.")
    print("="*60)

if __name__ == "__main__":
    profile_attention_layer()
