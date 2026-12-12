import argparse
import logging
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "src"))
from splitfed.models import CNNCifarClient, CNNCifarServer
from splitfed.train import SplitFedV1Trainer
from load_data_for_clients import dist_data_per_client
from util_functions import set_seed

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--num_rounds", type=int, default=100)
    ap.add_argument("--num_clients", type=int, default=100)
    ap.add_argument("--fraction_clients", type=float, default=0.1)
    ap.add_argument("--local_epochs", type=int, default=10)
    ap.add_argument("--lr_client", type=float, default=0.05)
    ap.add_argument("--lr_server", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--server_optim", type=str, default="sgdm")
    ap.add_argument("--server_momentum", type=float, default=0.9)
    ap.add_argument("--client_momentum", type=float, default=0.0)
    ap.add_argument("--log_file", type=str, default=None)
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s: %(message)s",
                         handlers=([logging.FileHandler(args.log_file)] if args.log_file else []) + [logging.StreamHandler()])

    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    client_loaders, test_loader = dist_data_per_client(
        os.path.join(HERE, "..", "data"), "CIFAR10", args.num_clients, 32, 0, device
    )

    trainer = SplitFedV1Trainer(
        client_cls=CNNCifarClient, server_cls=CNNCifarServer, num_classes=10,
        device=device, client_loaders=client_loaders, test_loader=test_loader,
        lr_client=args.lr_client, lr_server=args.lr_server,
        sample_fraction=args.fraction_clients, seed=args.seed, server_optim=args.server_optim,
        server_momentum=args.server_momentum, client_momentum=args.client_momentum,
    )
    logging.info(f"SplitFedV1 ({args.server_optim} server): CNN_Cifar/CIFAR-10, {args.num_clients} clients "
                 f"({args.fraction_clients*100:.0f}% sampled/round), {args.num_rounds} rounds, "
                 f"{args.local_epochs} local epoch(s), lr_client={args.lr_client}, lr_server={args.lr_server}, device={device}")
    trainer.train(args.num_rounds, args.local_epochs, log_every=5)
    logging.info("DONE")
