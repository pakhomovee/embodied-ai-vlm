# Keep replay and evaluation workers free of training imports.
if __name__ == "__main__":
    from so101.trainer.dagger import main

    main()
