import algorithm
import user
import video_creation
import torch
import pandas
import matplotlib.pyplot as plt
import numpy as np
import random
import datetime
import logging

logger = logging.getLogger(__name__)

def vectorize_video(tags, sentiments, tag_to_idx, total_tags: int = 3806):
    vector = torch.zeros(total_tags)
    for tag, sentiment in zip(tags, sentiments):
        if tag in tag_to_idx:
            idx = tag_to_idx[tag]
            vector[idx] = sentiment
    return vector

def graph_results(raw_user, user_feedback, algo_prediction, run_number=0, window=50):
    def smooth(data, w):
        if len(data) < w: return data
        return np.convolve(data, np.ones(w), 'valid') / w

    raw_user = np.array([torch.as_tensor(x).item() for x in raw_user])
    user_feedback = np.array([torch.as_tensor(x).item() for x in user_feedback])
    algo_prediction = np.array([torch.as_tensor(x).item() for x in algo_prediction])

    fig, ax = plt.subplots(figsize=(12, 6))

    ax.plot(raw_user, color='blue', alpha=0.1, label='_nolegend_')
    ax.plot(user_feedback, color='green', alpha=0.1, label='_nolegend_')
    ax.plot(algo_prediction, color='red', alpha=0.1, label='_nolegend_')

    ax.plot(smooth(raw_user, window), color='blue', linewidth=2, label="Actual User Sentiment")
    ax.plot(smooth(user_feedback, window), color='green', linewidth=2, label="TikTok Feedback (Masked)")
    ax.plot(smooth(algo_prediction, window), color='red', linewidth=2, label="Algorithm Prediction")

    ax.set_title(f"Run {run_number} | Sentiment vs. Prediction", fontsize=14)
    ax.set_ylabel("Score (-1.0 to 1.0)")
    ax.set_xlabel("Interaction Number")
    ax.legend(loc='upper left')
    ax.grid(True, which='both', linestyle='--', alpha=0.5)
    ax.set_ylim(-1.1, 1.1)
    
    fig.tight_layout()

    filename = f"./Results/results_run_{run_number}.png"
    fig.savefig(filename, bbox_inches='tight', dpi=150)
    
    plt.close(fig)


def train(
    df: pandas.DataFrame,
    lr: float = 0.001,
    epochs: int = 10000,
    batch_size: int = 100,
    tag_count: int = 3,
):
    # ! Edit user model here
    end_user = user.SentimentAwareUserModel()
    
    algo = algorithm.AlgoModel()
    optimizer = torch.optim.Adam(algo.parameters(), lr=lr, weight_decay=0.001)
    loss = torch.nn.MSELoss()
    tag_names = df["Name"].unique()
    tag_to_idx = {name: i for i, name in enumerate(tag_names)}
    raw_user_out = []
    user_feedback_out = []
    algo_prediction_out = []
    
    epsilon = 1.0
    min_epsilon = 0.1
    decay_steps = 2500
    epsilon_step = (epsilon - min_epsilon) / decay_steps

    try:
        for __ in range(epochs):
            logger.info(f"Epoch {__ + 1}/{epochs}")
            video_list = []

            for _ in range(batch_size):
                video = video_creation.video(df, tag_count)
                logger.debug(f"Creating video {_} with tags:")
                for i in range(video.size()):
                    logger.debug(f"\t{video.get_tags(i)} : {video.get_sentiment(i)}")
                raw_tags = video.get_tags()
                raw_sentiments = video.get_sentiment()
                video_vector = vectorize_video(
                    raw_tags, raw_sentiments, tag_to_idx, total_tags=len(df)
                )
                video_list.append(video_vector)

            videos_tensor = torch.stack(video_list)

            with torch.no_grad():
                video_prediction = algo.predict(videos_tensor)
                logger.debug(f"Predictions: {video_prediction}")

                # Epsilon-greedy implementation
                if random.random() < epsilon:
                    video_index = random.randint(0, batch_size - 1)
                    logger.info("!!! Algorithm is choosing a random video !!!")
                else:
                    video_index = torch.argmax(video_prediction)
                
                if epsilon > min_epsilon:
                    epsilon -= epsilon_step

                chosen_video = videos_tensor[video_index].unsqueeze(0)
                logger.info(
                    f"Algo chooses video {video_index} with score {video_prediction[video_index]}"
                )
                algo_prediction_out.append(video_prediction[video_index])

                raw_feedback = end_user.predict(videos_tensor[video_index]).unsqueeze(0)
                raw_user_out.append(raw_feedback)
                feedback = end_user.output(raw_feedback)
                user_feedback_out.append(feedback)
                logger.info(f"User gives feedback: {feedback} ({raw_feedback})")

            algo.train()
            optimizer.zero_grad()
            prediction = algo(chosen_video)

            current_loss = loss(prediction, feedback)
            current_loss.backward()
            optimizer.step()

            print(f"Epoch {__ + 1}/{epochs}")

    except KeyboardInterrupt:
        logger.info("Interrupt detected. Displaying results.")
        return raw_user_out, user_feedback_out, algo_prediction_out

    return raw_user_out, user_feedback_out, algo_prediction_out


def main():
    seed = 220082
    df = pandas.read_csv("./Dataset/tag_sentiment_map.csv")
    for i in range(0, 10):
        seed += i
        random.seed(seed)
        torch.manual_seed(seed)
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        log_filename = f"./Results/{timestamp}_run_{i}.log"
        
        root_logger = logging.getLogger()
        
        for handler in root_logger.handlers[:]:
            root_logger.removeHandler(handler)
            handler.close()
        
        new_handler = logging.FileHandler(log_filename)
        new_handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
        root_logger.addHandler(new_handler)
        root_logger.setLevel(logging.INFO)

        logger.info(f"--- Starting Run {i} ---")
        user_out, user_feedback, algo_prediction = train(df)
        graph_results(user_out, user_feedback, algo_prediction, i)
    
    return 0


if __name__ == "__main__":
    main()
