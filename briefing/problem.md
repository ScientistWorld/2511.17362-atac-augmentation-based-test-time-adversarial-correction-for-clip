# Problem

Make zero-shot image classification with a frozen CLIP ViT-B/32 robust to small adversarial image perturbations, at test time and without training a task-specific classifier.

The classifier is OpenAI CLIP ViT-B/32 used zero-shot: an image is encoded with CLIP's own preprocessing (bicubic resize of the 32x32 CIFAR image to 224x224, CLIP mean/std) and assigned the class whose text embedding of the prompt `a photo of a {class}.` has the highest cosine similarity. A defense may change anything that happens at inference time between the input image and the predicted label: how the image is processed, how CLIP is queried, how the image or text embeddings are used. It must keep using the provided CLIP ViT-B/32 as its model.

The adversary is fixed and does not know about the defense. Some inputs are attacked with L-infinity projected gradient descent against *undefended* CLIP: budget 4/255, step 1/255, 10 steps, uniform random start, rounded back to 8-bit pixels. The attack is either untargeted (push the true class down) or targeted (pull a randomly chosen wrong class up). Other inputs are clean. A defense does not know which inputs are attacked, which attack was used, or the label.

Data: CIFAR-10 and CIFAR-100 with their standard class names. The visible development slice is built from the CIFAR *training* split. The hidden test is built the same way from the CIFAR *test* split, which is not part of this workspace.

Success means classifying attacked images correctly (robust accuracy) while keeping clean-image accuracy close to undefended CLIP's. A defense that gives up more than 10 points of clean accuracy, relative to undefended CLIP on the same clean images, has failed.
