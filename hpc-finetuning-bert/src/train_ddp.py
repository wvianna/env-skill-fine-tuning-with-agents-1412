"""Ponto de entrada DDP: torchrun --standalone --nproc_per_node=2 src/train_ddp.py

O Trainer do Hugging Face detecta o ambiente torchrun e usa DDP automaticamente.
"""

from train import main

if __name__ == "__main__":
    main()
