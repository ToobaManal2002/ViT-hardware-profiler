# Vision Transformer Hardware Profiler & Tensor Extractor

## Project Overview
This repository serves as the foundational software anchor for an end-to-end Hardware/Software Co-Design framework targeting ViT acceleration. Before mapping complex transformer layers to Programmable Logic (PL) fabrics like Xilinx FPGAs, this tool tracks tensor dimensions and exports functional golden references for hardware testbenches.

## Key Technical Objectives
* **Dimension Analysis:** Maps execution layers from PyTorch's `vit_b_16` to trace sequence lengths ($N=197$) and hidden features ($D=768$).
* **Hardware Interfacing Baselines:** Converts floating-point activation structures into scaled 8-bit fixed-point formats (`INT8`).
* **Testbench Exporting:** Automatically generates clean hexadecimal vectors used to isolate and test individual RTL blocks (like Systolic Array matrix multipliers or Softmax modules) under simulation.

## How to Run & Replicate
1. Install dependencies:
   ```bash
   pip install torch torchvision
