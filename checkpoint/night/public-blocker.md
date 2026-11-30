# Released Craftax Classic PPO-RNN

The pinned release tree contains the 1B-frame Classic symbolic checkpoint. Its YAML specifies 512 hidden units, 4,096 environments, 128 rollout steps, eight minibatches, four update epochs and training seed 1052302743. The evaluation adapter uses recurrent memory, 17 native actions, and categorical sampling at temperature 1. Both research repositories and the compatible submodule are pinned in the model manifest.

The CPU VM retrieved release metadata and imported the original loader in an isolated environment. Checkpoint restoration still requires two binary files beneath `1000000000/default/ocdbt.process_0/d/`.

| Filename | Bytes | SHA-256 |
|---|---:|---|
| 369457b7c6608f1adf28eb88024d6b91 | 31,166,464 | 25bead7246dcfff317ab909012529b50f77ce42d2b976cd3d66baf4e3013ef6d |
| 6bb110a840637eede93e25f5356236f9 | 5,246,976 | f2e86dd7454e40b6286af72bd0c2c1a1df1914c39f1fef20c0a37f32accff16b |

The download redirects to us.aws.cdn.hf.co, which the VM could not access. The escalated download could not start because the sandbox could not enforce its deny-read rule across /var/run. Approval to use the alternate Colab transfer was requested. There is no native score or matched tool trajectory until a real restore executes. The downloader validates already-present files and resumes missing ones.

[Original project](https://github.com/mathisweil/craftax-ReMDM-planner) · [Pinned release](https://huggingface.co/mathisweil/remdm-craftax/tree/5b66c77b497777e4ffdcbf20c3563402e404daf8/checkpoints/ppo_agents/Craftax-Classic-Symbolic-v1-PPO_RNN-1000M) · [Release metadata and content hashes](public-tree.json) · [Commands](RUN.md)
