## A. How does generalization to unseen prompts vary with training data volume?

- How does mean recall across the 18 models change when the Experiment 6 RoPE + ECA CosFace model trains on nested, prompt-grouped subsets of approximately 12.5%, 25%, 50%, 75%, and 100% of the training passages?
- With validation prompts and checkpoint selection fixed, how much does mean recall change at each increase in training data?
- How do these differences vary across subset draws and training seeds at matched optimizer step counts and at the selected checkpoints?

## B. How does generalization to unseen prompts vary with embedding dimension?

- With the full training set, CosFace settings, and encoder structure fixed, how does mean recall change at 128, 256, 512, 768, and 1024 dimensions?
- How does the gap between training and unseen-prompt mean recall vary with dimension?
- How large is each paired difference from the 768-dimensional baseline across training seeds and held-out prompts?

## C. How does generalization to unseen prompts vary with contextual processing?

- With 768-dimensional embeddings, CosFace, and the data split fixed, how does replacing the kernel-3 depthwise convolution with a kernel-7 convolution or a stack of dilated depthwise convolutions change mean recall?
- How does adding a pointwise convolution after the kernel-3 depthwise convolution change mean recall?
- How does adding a lightweight self-attention layer before masked mean pooling change mean recall?
- How does replacing masked mean pooling with attentive pooling alone change mean recall?
- How do paired differences from the Experiment 6 baseline vary across passage lengths, model families, training seeds, and held-out prompts?
