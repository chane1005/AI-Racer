# Final Project Report — Group 20: AI Racer

![AI Racer Cover](images/Cover.png)

**Group Members:**

* B114020011 Yu-Cheng Chang (張宇承)
* B114020019 Shih-Chuan Tung (董世詮)
* B114020030 Yu-Hsiang Lo (羅榆翔)

**Problem:**
To satisfy curiosity and train an AI to drive a race car using deep learning.

**Solution:**
`accapi` from GitHub, ResNet-18 fine-tuning, and Reinforcement Learning.

**Surprising Findings:**
During Reinforcement Learning experiments, we found that simpler reward functions seemed to yield better results. For example, compared to calculating track completion progress, vehicle travel distance, or deviation from the track, focusing solely on speed gave the race car the best performance.

---

## A. Introduction

### a. Motivation

Because one of our group members recently started sim racing and could not make a breakthrough in lap times, we wanted to use this project to investigate whether deep learning could be used to train an AI that could serve as a learning reference.

### b. Purpose

To train an artificial intelligence model in the racing simulation game *Assetto Corsa Competizione* (ACC) to challenge the fastest lap record by learning track characteristics and multiple vehicle parameters. This system combines Deep Reinforcement Learning (specifically Soft Actor-Critic, SAC) to achieve real-time computation and decision-making.

### c. Background

*Assetto Corsa Competizione* (ACC) is a highly realistic racing simulator focused primarily on replicating GT3 championships, while expanding support to GT2 and GT4 cars via downloadable content (DLC). Due to its high realism and detailed physics engine, the game is widely regarded as a leader among racing simulators and is used as the official platform for several FIA-certified international esports competitions. Therefore, this project selected *Assetto Corsa Competizione* as the simulation environment and used sim-racing hardware to collect data for training autonomous driving models.

Compared to *Assetto Corsa Competizione* (released in 2018), its predecessor *Assetto Corsa* (released in 2013) has received sustained attention in academia and the sim-racing community due to its longer development history, superior stability, and high mod compatibility. Consequently, a large body of academic research and discussion articles on *Assetto Corsa* has emerged, covering autonomous driving model training and performance testing, which provided valuable references for this project.

However, through our literature review, we also discovered that Reinforcement Learning (RL) research based on this game environment faces several challenges. For instance, many studies point out that even after running a large number of episodes, there is still no guarantee that the racing agent can successfully complete a single lap. Even when some studies deliberately chose simpler tracks, model performance remained unstable, demonstrating that training a stable and efficient autonomous driving model in this environment is a challenging task. These challenges further provided the motivation and direction for our project.

### d. Approach

* **Modeling:** We used the fine-tuning method introduced in class, loading pre-trained weights into **ResNet-18** and then unfreezing the fourth layer (`layer4`) and the fully connected (`fc`) layer for training.
* **Training Data:** We attempted to use gameplay videos paired with CSV files as training data—an approach not covered in class—attaching the corresponding CSV telemetry records as indices to each video frame.
* **Research Methods:** In addition to the training models we were more familiar with from class, we also referenced related papers to try training with **Reinforcement Learning**.
* **Validation:** We fed real-time video frames and game data into the model to generate corresponding control actions to input back into the game. However, due to time constraints, although we have the code and model outputs, we were not able to successfully make the model control the game.
* **Reinforcement Learning:** We designed a racing agent that primarily uses vehicle speed, track completion progress, and alignment between the driving line and the track as the basis for learning.

### e. Novelty

We appear to be among the first to attempt this type of implementation in ACC, as almost all publicly available online resources are based on AC (or if others have done it in ACC, they have not made it public), so we could barely find relevant materials and had to use the previous title as a reference. Unlike most people who prefer using Reinforcement Learning for autonomous driving in AC, we attempted to use our own driving video footage and simultaneously recorded telemetry data for image recognition to analyze the acceleration and steering strategies the car should take, and then send those strategies to a virtual controller to drive the car. At the same time, we did not give up on Reinforcement Learning; we attempted to modify model hyperparameters to encourage the car to explore and make mistakes more willingly, thereby reducing the number of episodes required for the car to complete a full lap on its own.

---

## B. Details of the Approach

### a. Create Model (Supervised Learning — ResNet-18 Fine-Tuning)

#### i. Setting Up the Local Runtime Environment

We did not expect to run into problems right at the start. When attempting to install PyTorch, both the release and preview versions threw errors, and we discovered that PyTorch only supported up to Python 3.12 at the time, whereas our computer had Python 3.13 installed. As a result, we had to uninstall Python completely, reinstall version 3.12, update environment variables, and download the NVIDIA CUDA Toolkit from NVIDIA's official site to enable GPU acceleration. Setting up a compatible development environment took a considerable amount of time.

#### ii. Exporting In-Game Data

We mainly wanted to export two types of game data: complete race logs for training the base model, and real-time game data read programmatically.

* **Complete Race Logs (CSV):** Obtained via an ACC telemetry tool (*Telemetry v14.2 with JRE*), which automatically exports all data for a lap (including vehicle telemetry and track timing) as a CSV file upon completing a lap.
* **Real-Time Data (`accapi`):** Achieved using the `accapi` repository published on GitHub (which can be used as a package, though for convenience we imported it directly), successfully extracting car $X, Y, Z$ coordinates, vehicle speed, gear, and track conditions.
* **Challenges with Shared Memory & UDP:** We spent two weeks trying to export more real-time vehicle data. After trying all available tools and searching documentation, we found that ACC outputs data in two ways: *Broadcast* (used by tools like `accapi`, providing basic car and timing data) and *Shared Memory* (which outputs real-time physics data, including steering, RPM, throttle, and brake—the inputs we wanted for our model). Although we managed to export raw binary *Physical Packet* data via UDP, we lacked the tools or ability to decode this raw binary stream. After trying roughly 5 different codebases (including `ACC ShmemUDP Relay master`, `acbc master`, and telemetry broadcast tools), installing Visual Studio and Rust to build projects, and attempting various manual binary decoding methods, we had to give up on this approach and rely solely on the data accessible via `accapi`.

#### iii. Real-Time Image Output

1. Toward the end of the semester, we aimed to capture real-time screen frames and feed them directly into the deep learning model for inference, avoiding processing delays caused by saving image or video files. By optimizing the data flow and using a multithreaded architecture, we ensured stable multi-frame-per-second inference, removing the intermediate step of saving PNG files and passing captured frames directly in memory.
   * **Data Formatting:** Captured frames are formatted into RGB images using `Pillow`, then resized to $224 \times 224$ pixels and normalized to meet the deep learning model's input requirements.
2. To confirm that we were capturing the intended screen region, we used an OpenCV window to display the captured frame in real time. Originally intended as a temporary check, it proved so practical for verifying the feed that we kept it.
3. To support real-time screen capture and inference, we used multithreading to run screen capture and model inference on separate threads, avoiding blocking delays in a single thread and maximizing capture/inference frequency. Captured frames are passed from the capture thread to the inference thread via a shared `queue.Queue`.

#### iv. Training Data Description & Collection Method

1. **Source:** Collected manually using a racing simulator setup (steering wheel, direct-drive wheelbase, and pedals) on the **Monza** track in ACC. Our training data consists of videos and CSV datasets across three separate recordings: 1 lap, 7 laps, and 8 laps (16 laps total). Recording just the first usable 1-lap test dataset took about 1 hour, and practicing driving the car and track to smoothly record the other two longer datasets took no fewer than 200 laps in total. Even so, the training data is definitely still insufficient, which is discussed further in the conclusion.
2. **Video:** Captured via screen recording at $1280 \times 720$ resolution, $30\text{ FPS}$ in color, covering a full lap from a rolling start (non-zero initial speed) at the start/finish line. To simplify the video content and prevent the model from learning irrelevant elements, all hideable in-game UI elements were hidden or minimized.
3. **Dataset:** Automatically exported per lap by *Telemetry v14.2 with JRE* after finishing each lap.
4. **Cloud Storage Link:** Because the training video files are too large, they are hosted on Google Drive:
   [Training Video Dataset (Google Drive)](https://drive.google.com/drive/folders/1OnmUpyRRNM-aPDnKXyWVv3K05eHI7lsd?usp=sharing)

#### v. Data Preprocessing

1. **Video Preprocessing:** Converted videos to $160 \times 120$ resolution at $20\text{ FPS}$ in grayscale and standardized them to reduce the computational load during training.
2. **Dataset Preprocessing:** Removed less important or unused columns from the CSV dataset to form the training dataset (with standardization considered).
3. **Frame-to-Label Alignment:** Since both the video and CSV cover the start to the end of a lap (~1 minute 50 seconds), preprocessing yielded roughly $2,200$ video frames and over $7,000$ CSV rows. We proportionally mapped CSV records as labels onto the corresponding video frames (with a planned improvement to attach labels *before* downsampling the video frame rate to avoid positional drift), creating a complete dataset containing `(frame_tensor, label)` pairs.

| Original Video Frame | Processed Video Frame |
| :---: | :---: |
| ![Original Video Frame](images/Original_Video_Frame.png) | ![Processed Video Frame](images/Processed_Video_Frame.png) |

#### vi. Model Construction

1. We first used **ResNet-18** for fine-tuning, planning to move to deeper models for better performance once everything was verified to work. The model takes **vehicle speed**, **track** $X, Y$ **coordinates**, and the **video frame tensor** as inputs, and outputs **throttle percentage**, **brake percentage**, and **steering value**.
2. We split the original data $80\% / 20\%$ into training and test sets. Initially we used a random split, but realized this completely disrupted temporal order, so we switched to index-based `Subset` splitting. We also realized that on a single lap, an $80\% / 20\%$ sequential split meant $20\%$ of the track was never seen during training; however, adding the two longer datasets (15 additional laps) along with our shuffling strategy resolved this issue.
3. **Block-Shuffled Strategy (`create_shuffled_indices`):** Because driving data has strong temporal dependencies, pure random splitting/shuffling causes the model to lose its ability to learn sequential relationships. To resolve the conflict between temporal continuity and randomness, we implemented a custom segmented randomization function (`create_shuffled_indices`). It partitions the training data into fixed-length sub-sequences and randomly shuffles the order of these segments while preserving the internal continuity of each segment. This ensures the model learns temporal correlations in continuous data while avoiding overfitting to a fixed sequence order.

#### vii. Model Execution

1. Data retrieved from `accapi` is shared across scripts via `global` variables. For testing convenience, when no live game data is available, `0, 0, 0` is used as the default input, and `run_model` executes the model output.
2. **Real-Time Screen Input:** Using the Windows API (`win32gui`, `win32ui`) and Python, desktop frames are extracted as RGB images, formatted into input tensors with `Pillow` and `torchvision.transforms`, and processed using multithreading with a shared `queue.Queue` buffer to connect screen capture and model inference efficiently while reducing hardware overhead.
3. Unfortunately, due to time allocation issues, although we have the code for both model outputs and controlling the game, we were unable to get it running smoothly inside the game. We plan to continue researching this in our free time.

![Output of Our Model](images/Output%20of%20out%20model.png)

---

### b. Reinforcement Learning (Referenced from Reference [b])

Due to limited time and experience—and because we had never taken a Reinforcement Learning course—we primarily referenced existing online code and related papers for this section. On one hand, both online resources and our instructor warned us that RL models are difficult to train; on the other hand, out of curiosity, we still wanted to experience the challenges of this training paradigm firsthand and learn how it differs from other learning approaches. Below is a summary compiled from the referenced literature:

#### i. Data Collection

Data acquisition is achieved by using an in-game API to communicate with the outside world. The collected data is sent outside the game to an external Python script for computation and processing.

#### ii. Policy Network

In the SAC algorithm, the Actor learns a policy through the Policy Network. The Policy Network takes observations collected from the environment as input and outputs corresponding actions to guide the virtual controller:

* **Observations:** Track progress ($\rho$), vehicle speed ($V_t$), current world coordinates $(X, Y, Z)$, invalid lap flag (triggered when more than two tires go off-track), lap count, previous progress ($\rho_{t-1}$), vehicle velocity vector, and heading angle and lateral distance deviations from the track centerline.
* **Actions:** Throttle, brake, and steering wheel angle.

Training performance in SAC depends on several hyperparameters, including learning rate, discount factor for future rewards (`gamma`), exploration-exploitation weight (`alpha`), Polyak coefficient, batch size, buffer size, number of random exploration steps (`start_steps`), and number of environment interaction steps before gradient updates (`update_after`).

#### iii. Reward Shaping

We evaluated five reward functions:

1. **Speed ($R_1$):**
   $$R_1 = \frac{V_t}{V_{\max}}$$
   Rewards the agent based on the ratio of current speed to maximum speed, encouraging faster driving.
2. **Speed and Track Completion Progress ($R_2$):**
   $$R_2 = \frac{V_t}{V_{\max}} + \rho_t$$
   Introduces the agent's current track progress in addition to speed, further encouraging rapid forward movement.
3. **Delta Progress ($R_3$):**
   $$R_3 = \Delta \rho_t = \rho_t - \rho_{t-1}$$
   Rewards the incremental progress compared to the previous timestep, encouraging steady forward growth rather than simply maintaining speed.
4. **Speed and Delta Progress ($R_4$):**
   $$R_4 = \frac{V_t}{V_{\max}} + \Delta \rho_t$$
   Combines speed and progress change, encouraging both high speed and effective progress at every step.
5. **Angle and Centerline Deviation ($R_5$):**
   Introduces penalties for two track-related errors: heading error (deviation between the agent's direction and track direction) and center offset error (distance from the track centerline). Compared to progress, this prioritizes driving stability and avoids veering off-track or unstable driving.

#### iv. In-Game Setup

To ensure consistency and stability during training, we configured the game as follows:

* **Mode & Track:** Practice mode on **Silverstone 1967** (chosen for its relatively simple layout), with the car spawning on the starting line rather than in the pit lane.
* **Vehicle:** **Ferrari 458 GT2** with default tires.
* **Opponents:** Set to `0` so the focus remains solely on the agent's training and performance.
* **Conditions:** Enabled *Ideal Conditions* and *Penalties* (allowing the game to automatically detect whether the car stays within track limits).
* **Frame Rate:** Locked at $30\text{ FPS}$ to limit the number of steps the agent takes per second.
* **Control:** Configured as gamepad input, with additional tuning for `speed sensitivity`, `steering speed`, `steering gamma`, and `steering filter` since a virtual controller is used.
* **Transmission:** Set to automatic shifting so the agent can focus on steering and acceleration.

#### v. System Structure

To support the data collection architecture, the system consists of two parts communicating via local sockets, with a virtual joystick linking the external app to the game:

* **Assetto Corsa Application (In-Game):** Performs two key functions—transmitting API observations and resetting the car to its initial state. It continuously listens for game messages, fetches telemetry via the API, and sends it back over the socket. For resets, it listens for the `F10` key trigger to return the car to the starting position, after which the car moves according to inputs from the virtual controller managed by the standalone application.
* **Standalone Application (External):** Handles connection to the in-game app, the training model architecture, the replay buffer, virtual controller execution, and car resets. Following the 2018 SAC paper (Haarnoja et al.), the agent consists of a squashed Gaussian MLP **Actor** ($\pi_\phi$) and two MLP Q-network **Critics** ($Q_{\theta_1}, Q_{\theta_2}$), each composed of two hidden layers with 256 ReLU units. The replay buffer stores experience data from the Actor to provide training samples for the Critics. Actions generated by the Policy Network are sent to the virtual joystick, and a virtual `F10` keypress is triggered at the end of each episode to reset the car.

![SAC Architecture](images/standalone_application.png)

---

## C. Results

### a. Real-Time Screen as Input

![Real-Time Screen Input](images/Input_of_Real_time_screen_frame.png)

*(Real-time screen capture fed into the model for inference alongside the OpenCV preview window. Note: This test only verified using the screen frame as input first.)*

### b. Reinforcement Learning

Training was initialized using hyperparameters referenced from the related paper:

![Parameters for Training](images/Parameters_for_training.png)

Output metrics logged at the end of each episode:

![Output of Every Episode](images/Output_of_every_Episode.png)

Aggregated log output for each test run (`progress.txt`):

![Output of Every Test](images/Output_of_every_Test.png)

Training results are divided into five groups according to the five reward functions. Aside from each function's specific terms, all five share common reward rules: going off-track or progressing too slowly returns a penalty, while passing specific track checkpoints grants a bonus. Because fully training every configuration requires an enormous amount of time—and papers note that even $10,000$ episodes may not suffice to complete a full lap—we did not run a very large number of episodes for each configuration. The results are summarized below:

| Reward Function | Highest Episode Avg Speed (`EpAvgSpeed High`) | Max Track Distance (`Dist High (%)`) | Training Video |
| :--- | :---: | :---: | :---: |
| **$R_1$:** speed | **61.13** | **27.93%** | [YouTube](https://youtu.be/QV016BXqWxI) |
| **$R_2$:** speed, progress | 36.58 | 14.99% | [YouTube](https://youtu.be/puR33zZ12nc) |
| **$R_3$:** delta progress | 34.56 | 12.9% | [YouTube](https://youtu.be/M3uI-oXLAlc) |
| **$R_4$:** speed, delta progress | 11.68 | 5.6% | — |
| **$R_5$:** speed, error from center | 5.04 | 2.19% | — |

**Analysis:**

* Based on the recorded highest episode average speed and farthest distance traveled, some numbers are modest—likely due to insufficient training episodes—but the data still holds reference value. For example, $R_1$ achieved the fastest speed among all five reward functions, though this may also be aided by the initial straightaway of the track, where even if not driving perfectly straight, the car could hug the wall to achieve better distance.
* A major issue encountered while training $R_5$ was that the car tended to get stuck at a fixed spot shortly after leaving the starting line. We believe this occurred because the agent learned that moving forward not only lowered its average speed but also risked deviating from the track and incurring penalties, so it preferred staying in place to obtain a higher score. Since we did not have enough time for exhaustive training, we modified the model's hyperparameters to place greater weight on short-term returns and speed up policy updates, encouraging the car to explore forward rather than remaining stationary.

---

## D. Discussion and Conclusions

This project explored applying deep learning and reinforcement learning to autonomous racing in *Assetto Corsa Competizione* (ACC). Ultimately, we built preliminary autonomous driving models using both supervised deep learning and reinforcement learning (RL), and conducted an in-depth analysis of the training process and results.

* **Balancing Randomness and Temporal Continuity:** One of our main challenges in data processing was balancing randomness with temporal continuity. Because a racing simulator is a dynamic environment where every action depends on previous states, we adopted a custom segmented randomization method (`create_shuffled_indices`) to randomly sample contiguous time segments, preventing overfitting to a single time window while improving generalization. For future work, we can expand dataset diversity across different tracks, weather conditions, and car setups, and introduce dedicated time-series architectures covered in class—such as **LSTM** or **GRU**—to better capture long-term dependencies and improve prediction accuracy.
* **Reinforcement Learning Improvements:** Because we did not complete full-scale training, the RL model still has significant room for growth—especially noting that when the reward function focused solely on speed ($R_1$), the car was more willing to accelerate and also achieved better progress. Two key areas for future improvement are: (1) refining the reward functions, since none of the current five enabled the car to complete a full lap, and (2) training across multiple tracks to prevent overfitting to a single circuit and improve generalization. In short, our results suggest that simpler reward modes (such as focusing solely on speed) outperform complex composite reward strategies.
* **Personal Reflections:** This project was very challenging yet genuinely fun—from figuring out how to process videos, merge datasets, and train models, to extracting real-time telemetry, every step was a brand-new experience. Searching forums and asking questions also gave us a chance to practice our English. While we admittedly overestimated our initial capabilities, gaining a deeper understanding of reinforcement learning and deep learning was well worth it. By the end, we treated the project as seeing how far we could push ourselves within the given time. Although we are happy with what we achieved, it is a bit of a pity that many parts felt just one step away from being even better—especially having working model outputs without successfully getting the car to drive itself in-game. We hope this project is just a beginning, and that we can continue refining it in the future to truly get the car moving on its own.

---

## E. Statement of Individual Contribution

* **Yu-Cheng Chang (張宇承) — 33.33%:** Reinforcement Learning model research and training (`GitHub - ACRL`), including literature review and synthesis, model design, output evaluation, follow-up discussion, and written report.
* **Shih-Chuan Tung (董世詮) — 33.33%:** Modeling, dataset collection (driver), data preprocessing, video preprocessing, real-time data acquisition, literature review and synthesis, model design, output evaluation, follow-up discussion, and written report.
* **Yu-Hsiang Lo (羅榆翔) — 33.33%:** Real-time video acquisition, connecting captured video to the model as input, literature review and synthesis, model design, output evaluation, follow-up discussion, and written report.

---

## F. References

1. Tuomas Haarnoja, Aurick Zhou, Pieter Abbeel, and Sergey Levine. 2018. *Soft Actor-Critic: Off-Policy Maximum Entropy Deep Reinforcement Learning with a Stochastic Actor*. arXiv:1801.01290 [cs.LG].
2. Ruiter, J. de (2024). *Developing Effective Autonomous Driving for Sim Racing through Reinforcement Learning in Assetto Corsa*.
3. Remonda, A., Hansen, N., Raji, A., Musiu, N., Bertogna, M., Veas, E. E., & Wang, X. (2024). *A simulation benchmark for autonomous racing with large-scale human data*. arXiv.
4. Telemetry v14.2 with JRE: https://www.overtake.gg/threads/telemetry-tool-for-acc.187592/
5. GitHub - `accapi`: https://github.com/EmperorCookie/accapi
