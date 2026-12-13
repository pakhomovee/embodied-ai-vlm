# Keep simulator subprocesses free of PyTorch imports.
if __name__ == "__main__":
    from so101.trainer.ppo import main

    main(algorithm="grpo")
