# Problem Definition

What problem does this paper address? Write this so that someone with no knowledge of the paper can understand what needs to be solved and how success is measured.

Do NOT describe the paper's method or solution here — only the problem itself. Think about if a future scientist agent try to solve this problem from scratch without knowing what approach the paper took. If you leak the solution, you compromise the benchmark.

## Research Question

<!-- What problem or challenge does this paper tackle? What gap in existing work does it address? -->

## Why It Matters

<!-- Why is this problem important? What would a good solution enable? Make it short -->

## Success Criteria

<!-- What would a successful solution look like? What properties should it have? This is about the goal, not the paper's specific approach. Make it short -->
# Problem

Evaluate zero-shot image classification robustness for CLIP-style vision-language models under small image-space adversarial perturbations.

The official scored task instances packaged here use CIFAR-10 and CIFAR-100 test images with their standard class names. For each image, a method receives only the image and the class-name prompt set, then must output class predictions for both clean and adversarially perturbed inputs. The adversary is untargeted projected gradient descent under an L-infinity perturbation budget of 4/255, 10 attack steps, step size 1/255, and random start.

Success is measured by robust accuracy on adversarial examples while retaining useful clean accuracy. A valid method may alter inference-time processing or representations, but evaluation reads prediction artifacts and does not call method code.
