# Problem

Evaluate zero-shot image classification robustness for CLIP-style vision-language models under small image-space adversarial perturbations.

The official scored task instances packaged here use CIFAR-10 and CIFAR-100 test images with their standard class names. For each image, a method receives only the image and the class-name prompt set, then must output class predictions for both clean and adversarially perturbed inputs. The adversary is untargeted projected gradient descent under an L-infinity perturbation budget of 4/255, 10 attack steps, step size 1/255, and random start.

Success is measured by robust accuracy on adversarial examples while retaining useful clean accuracy. A valid method may alter inference-time processing or representations, but evaluation reads prediction artifacts and does not call method code.
