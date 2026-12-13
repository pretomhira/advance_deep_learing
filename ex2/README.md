\# Exercise 2 - Diffusion Models



\## Exercise 2.1 - Understanding the code and diffusion models

The goal of this exercise was to get familiar with the provided code and understand how diffusion models work.



\### Code structure

The three main files that we work with are:

\- `ex02\_diffusion.py` - contains the diffusion process, noise schedules, sampling and loss calculation.

\- `ex02\_model.py` - contains the U-Net architecture, which is used to predict the noise.

\- `ex02\_main.py` - loads the dataset, creates the model, manages training and testing, and saves the results.



\### How does a diffusion model work?

There is a cat example in the instruction:

1\. We start with an original image of a cat.

2\. We add some random noise to the image.

3\. We gradually add more noise until the original image is no longer recognizable. This is called forward diffusion.

4\. We train a neural network to predict the noise that was added to an image at a given timestep.

5\. Once the network is trained, we can start with random noise and use the network to gradually remove it. This is called reverse diffusion.

6\. At the end, we obtain a newly generated image.



The important thing is that the network learns to predict the noise, not the original image directly.



\### Main parameters

\- \*\*Timesteps (T):\*\* the number of steps in the diffusion process.

\- \*\*Beta (β):\*\* determines how much noise is added at each diffusion step.

\- \*\*Beta scheduler:\*\* determines how beta changes over the timesteps.

\- \*\*Epochs:\*\* how many times the model goes through the training dataset.

\- \*\*Learning rate:\*\* determines the size of the parameter updates during training.

\- \*\*Batch size:\*\* the number of training images processed before one update of the model parameters.



\### Possible questions during the defense

\*\*What is the difference between forward and reverse diffusion?\*\*

Forward diffusion adds noise to an image, while reverse diffusion gradually removes noise to generate a new image.



\*\*What does the U-Net predict?\*\*

It predicts the noise added to the image, based on the noisy image and the current timestep.



\*\*Does the forward diffusion process need to be trained?\*\*

No. Adding noise is defined mathematically. We only need to train the network used in the reverse process.



\*\*Why do we provide the timestep to the U-Net?\*\*

Because the network needs to know at which stage of the diffusion process it is working. Removing noise at an early timestep is different from removing noise from an almost completely noisy image.



\*\*What is the difference between epochs and timesteps?\*\*

Epochs describe the training duration, while timesteps describe the diffusion process itself.



\*\*Do we need an original image to generate a new image?\*\*

No. During generation, we start with random Gaussian noise.





\## Exercise 2.2 - The Diffusion Process: Forward and Backward



\### What was the task?

In this exercise, we had to implement the forward and reverse diffusion processes, the loss calculation, testing and visualization. We also had to train the model with different hyperparameters and compare the results.



\### What did we implement?

\*\*In `ex02\_diffusion.py`:\*\*

\- `\_\_init\_\_()` - precomputes the values needed for forward and reverse diffusion.

\- `q\_sample()` - adds noise to an original image at a given timestep.

\- `p\_sample()` - performs one reverse diffusion step. (In Exercise 2.3, I had to slightly modify the implementation of this function. So, the results of Exercise 2.2 were generated using the original implementation, while the results of Exercises 2.3 and 2.4 were generated using the modified version.)

\- `sample()` - performs the entire reverse diffusion process, starting from random noise. 

\- `p\_losses()` - calculates the difference between the actual noise and the noise predicted by the U-Net. 

\*\*In `ex02\_main.py`:\*\*



\- Implemented the testing function to evaluate the model on validation and test data.

\- Added visualizations of forward and reverse diffusion.

\- Added functionality to generate and save new images.



\### What are beta and alpha?

\- \*\*Beta (β)\*\* determines how much noise is added at each individual diffusion step.

\- \*\*Alpha (α = 1 − β)\*\* determines how much of the previous signal is preserved at that step.

\- \*\*Alpha cumprod (ᾱ)\*\* is the cumulative product of alphas. It describes how much of the original signal is preserved after multiple diffusion steps.



We calculate these values in `\_\_init\_\_()` so that we do not have to calculate them again at every diffusion step.

In this exercise, we used a linear beta schedule, where beta increases linearly from 0.0001 to 0.02.



\### Forward diffusion - `q\_sample()`

We take an original image, a timestep and random Gaussian noise.

Using Equation (4) from the exercise sheet, we combine the original image with the noise:

`x\_t = sqrt(alpha\_bar\_t) \* x\_0 + sqrt(1 - alpha\_bar\_t) \* noise`



The advantage of this equation is that we can directly generate a noisy image at any timestep without going through all previous diffusion steps.



\### Reverse diffusion - `p\_sample()` and `sample()`

During generation, we start with random Gaussian noise.

At every timestep:

1\. The U-Net receives the current noisy image and the timestep.

2\. It predicts the noise.

3\. We calculate the mean of the reverse distribution using the predicted noise.

4\. We add random Gaussian noise scaled by the square root of beta, except at the final step.

5\. We repeat this process until we obtain the final image.



`p\_sample()` performs one step, while `sample()` performs the entire process.

At first, I implemented this function based on Equation (8) from the exercise sheet. In Exercise 2.3, I had some problems with the cosine scheduler, so I had to change this function a bit and add clipping.



\### Loss function - `p\_losses()`

During training, we know which random noise we added to the image. Therefore, we can compare this noise with the prediction of the U-Net.

We implemented two loss functions:

\- \*\*L1 loss:\*\* mean absolute difference between the actual and predicted noise.

\- \*\*L2 loss (MSE):\*\* mean squared difference between the actual and predicted noise.



We used MSE for our training experiments.

A lower MSE means that the model predicts the noise more accurately. However, it does not necessarily mean that the generated images look better.



\### Experiments

We experimented with:

\- Learning rates: 0.003, 0.001, 0.0003 and 0.0001.

\- Diffusion timesteps: 50, 100 and 200.

\- Training duration: 5 and 10 epochs.



All experiments used the linear beta scheduler.



\### Results and observations

The table shows the MSE for different learning rates and numbers of timesteps. I also plotted the training and validation loss and compared the generated images.

\- The loss decreased quite fast in the first epochs and then decreased more slowly.

\- With 200 timesteps, we generally got lower MSE than with 50 or 100 timesteps.

\- However, more timesteps also change how much noise is added to the images. So a lower MSE does not always mean better-looking images.

For the next exercise (2.3), I decided to use 200 timesteps and a learning rate of 0.001 to compare different beta schedulers.



\### Possible questions during the defense

\*\*What happens if we increase beta?\*\*

More noise is added at each corresponding forward diffusion step, and more information from the previous image is destroyed.



\*\*What happens if beta is too small?\*\*

The image may not become sufficiently noisy by the end of the forward diffusion process. This can create a mismatch because generation starts from pure Gaussian noise.



\*\*What happens if we increase the number of timesteps?\*\*

With our fixed linear beta range, the total amount of accumulated noise increases. The reverse process also requires more steps, making image generation slower. More timesteps do not automatically guarantee better images.



\*\*Does increasing the number of timesteps make training proportionally slower?\*\*

No. During training, we randomly select a timestep for each image and directly calculate the corresponding noisy image using `q\_sample()`. We do not perform all diffusion steps for every training image.



\*\*What happens if the learning rate is too high?\*\*

The parameter updates may become too large, making training unstable or preventing convergence.



\*\*What happens if the learning rate is too low?\*\*

The model learns more slowly and may require more epochs.



\*\*What happens if we train for more epochs?\*\*

The model has more opportunities to learn noise prediction and may generate better images. However, improvements can become smaller over time.



\*\*Why do we use the square root of beta when adding noise?\*\*

Beta represents the variance. To scale standard Gaussian noise, we need the standard deviation, which is the square root of beta.



\*\*Why do we not add random noise in the final reverse step?\*\*

Because we want to obtain the final clean image without introducing additional randomness.



\*\*Why does the training loss fluctuate?\*\*

Each batch contains different images, randomly selected timesteps and randomly generated noise. Therefore, the difficulty of noise prediction varies between batches.



\*\*Why do we need validation and test sets?\*\*

The validation set helps us compare configurations and select hyperparameters. The test set is used to evaluate the final trained model on unseen data.



\*\*Does the lowest MSE always mean the best generated images?\*\*

No. MSE measures the accuracy of noise prediction, not directly the visual quality or diversity of generated images.







\## Exercise 2.3 - Alternative Beta Schedulers

\### What was the task?

In Exercise 2.2, we used only the linear beta scheduler. Now we had to implement two other schedulers (cosine and sigmoid), plot all three schedulers and compare the training results and generated images.



\### What did we change in the code?

In `ex02\_diffusion.py`:

\- `cosine\_beta\_schedule()` - implemented based on the paper by Nichol and Dhariwal.

\- `sigmoid\_beta\_schedule()` - implemented based on Equation (10) from the exercise sheet.

\- `p\_sample()` - I had to change this function a bit because of problems with image generation when using the cosine scheduler.



In `ex02\_main.py`:

\- Added the possibility to select different beta schedulers.

\- Added a function to plot and compare the three beta schedulers.



\### What is the difference between the schedulers?

All three schedulers determine how much noise we add at different timesteps, but they do it in different ways.

\- \*\*Linear:\*\* beta increases linearly. We add less noise at the beginning and more towards the end.

\- \*\*Cosine:\*\* we define how much of the original signal should remain using a cosine function and calculate beta from it. The signal disappears more slowly at the beginning, and beta increases strongly towards the end.

\- \*\*Sigmoid:\*\* beta increases slowly at the beginning, faster in the middle and slowly again towards the end.



\### Problem with the cosine scheduler

When I first trained the model with the cosine scheduler, the loss looked good, but the generated images were almost completely black and white.

At first, I thought that the problem was the learning rate or that the model needed more training. I tried a lower learning rate, but it did not solve the problem.

I decided to check the minimum, maximum, mean and standard deviation of the image values during reverse diffusion.

I noticed that the values were getting too large during the reverse process. At the final step, some values were around -15 and +10, even though our original images were normalized to the range \[-1, 1].



\### How did I solve the problem? 



I changed the implementation of `p\_sample()`. (according to OpenAI forum:))

Instead of directly calculating the mean using the predicted noise, I first calculated the predicted original image (`pred\_x0`).

Then I added:

`pred\_x0 = pred\_x0.clamp(-1, 1)`



This is called clipping. It means that:

\- If a value is smaller than -1, we set it to -1.

\- If a value is larger than 1, we set it to 1.

\- If a value is between -1 and 1, we leave it unchanged.



Then I used this clipped image to calculate the mean for the reverse diffusion step.

I tested this change using the same trained model, without training it again. The generated images looked much better, so the problem was in the sampling process.

I kept this implementation for all three schedulers in Exercise 2.3 and also for Exercise 2.4.



\### Experiments

To compare the schedulers, I used the same parameters for all three:

\- Timesteps: 200

\- Learning rate: 0.001

\- Batch size: 64

\- Epochs: 5 and 150

\- Seed: 1



I wanted to see the differences between the schedulers without changing other parameters.



\### Results and observations

Test MSE after 150 epochs:

| Scheduler | Test MSE |

|---|---:|

| Linear | 0.067224 |

| Cosine | 0.055777 |

| Sigmoid | 0.101975 |



The cosine scheduler had the lowest MSE, followed by the linear and sigmoid schedulers.



However, we should remember that different schedulers add different amounts of noise at different timesteps. This means that the model learns to predict noise under different conditions, so we should also compare the generated images, not only the MSE.



After 150 epochs, the generated images were more recognizable than after 5 epochs.

I decided to use the cosine scheduler for Exercise 2.4.



\### Possible questions during the defense

\*\*Why do we need a beta scheduler?\*\*

Because we need to decide how much noise to add at each timestep.



\*\*Why do we use different schedulers?\*\*

Because the way we add noise can affect how the model learns and how good the generated images are.



\*\*Why does beta increase so much at the end of the cosine scheduler?\*\*

Because the cosine scheduler is designed to remove almost all of the original signal by the final timestep.



\*\*Why do we limit the maximum beta to 0.999 in the cosine scheduler?\*\*

Because if beta is equal to 1, alpha becomes 0, which can cause division by zero during reverse diffusion.



\*\*Why did the cosine scheduler generate black and white images even though the loss was low?\*\*

The model could predict noise quite well on average, but during sampling, errors could accumulate and the image values became too large. When converting these values into an image, many pixels became completely black or white.



\*\*What is clipping and why did we use it?\*\*

Clipping keeps the predicted original image within the range \[-1, 1], which is the range of our normalized training images. This helped to keep the reverse diffusion process more stable.



\*\*Do we clip the predicted noise or the predicted original image?\*\*

We clip the predicted original image (`pred\_x0`), not the noise.



\*\*Did we have to train the model again after adding clipping?\*\*

No. The change was made in `p\_sample()`, which is used during image generation. It did not change the training process or the loss function.



\*\*Why did we not change `q\_sample()`?\*\*

Because adding noise during forward diffusion was not the problem. The problem appeared when generating images during reverse diffusion.



\*\*Why did we use the same parameters for all three schedulers?\*\*

Because we wanted to compare the influence of the scheduler itself.



\*\*Is the cosine scheduler always better than the linear scheduler?\*\*

No. It depends on the dataset, the model and the training settings.



\*\*Why does the sigmoid scheduler have a higher MSE?\*\*

One possible reason is that it produces a different distribution of noise levels during training. Predicting noise at different noise levels can be more or less difficult. A higher MSE alone does not prove that the scheduler is worse.





\## Exercise 2.4 - Classifier-Free Guidance for DDPMs

\### What was the task?

Until now, our model could generate images, but we could not decide what kind of image it should generate. For example, we could generate an image, but we could not tell the model that we wanted a cat instead of a car. In this exercise, we had to implement classifier-free guidance (CFG) to have more control over the generated images.



\### How does classifier-free guidance work?

We train the same model in two ways:



\- \*\*Conditional:\*\* the model receives the noisy image, the timestep and the class label.

\- \*\*Unconditional:\*\* the model receives the noisy image and the timestep, but no information about the class.



During training, we randomly replace some class labels with a null token.



We used `p\_uncond = 0.1`, which means that in around 10% of the cases, the model does not receive information about the class.



Thanks to this, we do not need to train two separate models. The same model learns both conditional and unconditional noise prediction.



\### What did we change in the code?

\*\*In `ex02\_model.py`:\*\*



\- Added a class embedding using `nn.Embedding`.

\- Added a null class.

\- Added class embeddings to the ResNet blocks.

\- Changed the `forward()` function to accept class labels.

\- Added random replacement of class labels with the null class during training.



CIFAR-10 has 10 classes (0-9), so we created 11 embeddings. The additional embedding (10) represents the null class.



\*\*In `ex02\_diffusion.py`:\*\*



\- `p\_losses()` - added class labels so that the U-Net can use them during training.

\- `p\_sample()` - added conditional and unconditional noise prediction and combined them using Equation (11).

\- `sample()` - added the class labels and guidance factor `w`.



\*\*In `ex02\_main.py`:\*\*



\- Added the possibility to enable or disable classifier-free guidance.

\- Changed the training and testing functions to pass class labels to the model.

\- Added image generation for different values of `w`.



If we set `class\_free\_guidance = False`, we can still use the model without CFG, as in the previous exercises.



\### What is the guidance factor (w)?

During image generation, the model predicts the noise twice:



1\. With information about the class (`noise\_cond`).

2\. Without information about the class (`noise\_uncond`).



Then we combine both predictions using Equation (11) from the exercise sheet:



`predicted\_noise = (1 + w) \* noise\_cond - w \* noise\_uncond`



The parameter `w` determines how strongly we want to guide the model towards the selected class.

\- `w = 0` - normal conditional prediction, without extra guidance.

\- Higher `w` - stronger guidance towards the selected class.

\- Too high `w` - images may look less natural and have too much contrast or saturation.



\### Experiments

We used the following parameters:

\- Scheduler: cosine

\- Timesteps: 200

\- Learning rate: 0.001

\- Batch size: 64

\- Epochs: 15 and 150

\- Unconditional probability: 0.1

\- Target class: Cat (class 3)

\- Guidance factors: 0, 1, 2, 3, 4, 5

\- Seed: 1



I used the same seed for each value of `w` so that we could start with the same random noise and see what changes when we change only `w`.



\### Results and observations

| Metric | 15 epochs | 150 epochs |

|---|---:|---:|

| Training MSE | 0.058553 | 0.055763 |

| Validation MSE | 0.058496 | 0.055636 |

| Test MSE | 0.057909 | 0.056130 |



After 15 epochs, the images were still quite blurry. After 150 epochs, the cats were much easier to recognize.

Even though the MSE did not decrease much, we could see a bigger difference in the generated images.

With higher values of `w`, the features of the cats became more visible. However, with `w = 4` and `w = 5`, some images also became more saturated and had stronger contrast.

We do not have to train the model again to change `w`, because this parameter is only used during image generation.



\### Possible questions during the defense

\*\*What is the difference between conditional and unconditional generation?\*\*

In conditional generation, we tell the model what class we want to generate. In unconditional generation, we do not provide this information.



\*\*What is a class embedding?\*\*

It converts a class label, for example 3 for a cat, into a vector that the network can use together with the time embedding.



\*\*Why do we have 11 embeddings if CIFAR-10 has only 10 classes?\*\*

The additional embedding represents the null class, which means that no class information is provided.



\*\*What is a null token?\*\*

It tells the model that it should predict the noise without knowing the class.



\*\*Why do we randomly remove class information during training?\*\*

Because we want the same model to learn how to predict noise both with and without class information.



\*\*What happens if we set p\_uncond = 0?\*\*

The model always receives class information during training, so it does not learn proper unconditional prediction.



\*\*What happens if we set p\_uncond = 1?\*\*

The model never receives class information, so it does not learn conditional prediction.



\*\*What happens if we increase p\_uncond from 0.1 to 0.2?\*\*

The model trains without class information more often, but it also has fewer opportunities to learn the connection between images and their classes.



\*\*What is the difference between p\_uncond and w?\*\*

`p\_uncond` is used during training and controls how often we remove class information.

`w` is used during image generation and controls the strength of the guidance.



\*\*Is w = 0 unconditional generation?\*\*

No. Based on our formula, if `w = 0`, we get only `noise\_cond`. The model still receives information about the class.



\*\*Which value of w would give us unconditional prediction?\*\*

`w = -1`, because only `noise\_uncond` remains in our formula.



\*\*Does a higher w always give better images?\*\*

No. It can make the class more recognizable, but if the guidance is too strong, the images can look less natural and become less diverse.



\*\*Do we need to train the model again to generate another class?\*\*

No. We can use the same trained model and simply change the class label during sampling.



\*\*Do we need to train the model again to change w?\*\*

No. We can load the same checkpoint and generate images with different guidance factors.



\*\*Why is it called classifier-free guidance?\*\*

Because we do not need a separate classifier to guide the generation. We use the conditional and unconditional predictions of the same diffusion model.



\*\*Why is sampling with CFG slower?\*\*

Because at each reverse diffusion step, we make two predictions with the U-Net instead of one.



\*\*Why do we use the same seed when comparing different values of w?\*\*

Because we want to start with the same random noise. This makes it easier to see the effect of changing `w`.

















