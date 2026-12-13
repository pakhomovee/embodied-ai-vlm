# Spawned simulator workers do not need to import PyTorch or TorchRL.
if __name__ == "__main__":
    from so101.trainer.ppo import main

    main()
