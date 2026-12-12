import argparse
import logging
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "src"))
from models import ResNet20_GN
from data import iid_split_cifar_clients
from fl import PlainFLTrainer
from utils import set_seed

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--algorithm", required=True, choices=["FedAvg", "FedAvgM", "FedAdam", "MimeLite", "SCAFFOLD"])
    ap.add_argument("--num_clients", type=int, default=20)
    ap.add_argument("--fraction_clients", type=float, default=0.75)
    ap.add_argument("--num_rounds", type=int, default=100)
    ap.add_argument("--local_epochs", type=int, default=3)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--local_lr", type=float, default=0.05)
    ap.add_argument("--global_lr", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--data_dir", type=str, default=os.path.join(HERE, "..", "data"))
    ap.add_argument("--log_file", type=str, default=None)
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s: %(message)s",
                         handlers=([logging.FileHandler(args.log_file)] if args.log_file else []) + [logging.StreamHandler()])

    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    client_loaders, test_loader = iid_split_cifar_clients(args.num_clients, args.batch_size, seed=args.seed, data_path=args.data_dir)

    trainer = PlainFLTrainer(
        model_cls=ResNet20_GN, num_classes=10, device=device,
        client_loaders=client_loaders, test_loader=test_loader,
        algorithm=args.algorithm, local_epochs=args.local_epochs,
        local_lr=args.local_lr, global_lr=args.global_lr,
        sample_fraction=args.fraction_clients, seed=args.seed,
    )
    logging.info(f"Plain FL: {args.algorithm}, ResNet20-GN/CIFAR-10, {args.num_clients} clients "
                 f"({args.fraction_clients*100:.0f}% sampled/round), {args.num_rounds} rounds, "
                 f"{args.local_epochs} local epochs, batch={args.batch_size}, local_lr={args.local_lr}, "
                 f"global_lr={args.global_lr}, device={device}")
    trainer.train(args.num_rounds, log_every=5)
    logging.info("DONE")
