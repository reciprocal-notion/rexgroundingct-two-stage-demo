from upload_full_to_modelscope import main


if __name__ == "__main__":
    print(
        "This compatibility entry point now uses upload_full_to_modelscope.py. "
        "It uploads the folder in SDK batches instead of creating one commit per file.",
        flush=True,
    )
    main()
