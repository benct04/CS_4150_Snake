import numpy as np
import keras
from snake import SnakeGame 
import tensorflow as tf
import matplotlib.pyplot as plot

# Configuration parameters for the whole setup
seed = 4
gamma = 0.99  # Discount factor for past rewards
epsilon_min = 0.01  # Minimum epsilon greedy parameter
epsilon_max = 1.0  # Maximum epsilon greedy parameter
epsilon_interval = (
    epsilon_max - epsilon_min
)  # Rate at which to reduce chance of random action being taken
batch_size = 32  # Size of batch taken from replay buffer
max_steps_per_episode = 10000
max_episodes = 1000  # Limit training episodes, will run until solved if smaller than 1
num_actions = 4


def make_snake_model():
    return keras.Sequential(
            [
                keras.Input(shape=(10,), batch_size=1),
                keras.layers.Dense(64, activation="relu"),
                keras.layers.Dense(64, activation="relu"),
                keras.layers.Dense(num_actions, activation="linear")
                ]
            )

def get_model_inputs(state: SnakeGame):
    result = []
    directions = [(1,0), (0,1), (-1,0), (0, -1)]
    for direction in directions:
        pos = state.snake[0]
        found = False
        distance = 0
        while not found:
            pos = (pos[0] + direction[0], pos[1] + direction[1])
            distance += 1
            currentvalue = state.board[pos[0]][pos[1]]
            if (currentvalue == 0 or currentvalue == 3):
                result.append(distance)
                result.append(currentvalue / 3)
                found = True
    food_distance = (state.food[0] - state.snake[0][0], state.food[1] - state.snake[0][1])
    result.append(food_distance[0])
    result.append(food_distance[1])
    return result




def train_snake(width: int, height: int):
    model = make_snake_model()
    model_target = make_snake_model()
    optimizer = keras.optimizers.Adam(learning_rate=0.001, clipnorm=1.0)
    action_history = []
    state_history = []
    state_next_history = []
    rewards_history = []
    done_history = []
    episode_reward_history = []
    running_reward = 0
    episode_count = 0
    frame_count = 0
    epsilon = 1.0
    # Number of frames to take random action and observe output
    epsilon_random_frames = 2000
    # Number of frames for exploration
    epsilon_greedy_frames = 10000.0
    # Maximum replay length
    # Note: The Deepmind paper suggests 1000000 however this causes memory issues
    max_memory_length = 100000
    # Train the model after 4 actions
    update_after_actions = 4
    # How often to update the target network
    update_target_network = 10000
    # Using huber loss for stability
    loss_function = keras.losses.Huber()
    frame_count_history = []
    rolling_average_frames_history = []

    while True:
        game = SnakeGame(width=width, height=height)
        episode_reward = 0
        episode_frame_count = 0
        for timestep in range(1, max_steps_per_episode):
            frame_count += 1
            episode_frame_count += 1

            action = -1
            state = get_model_inputs(game)
            # print(state)
            # print(game.render())
            if frame_count < epsilon_random_frames or epsilon > np.random.rand(1)[0]:
                # print("random action")
                action = np.random.choice(num_actions)
                try:
                    game.step(["s", "d", "w", "a"][action])
                except ValueError:
                    if action == 3:
                        action = 0
                    else: 
                        action += 1
                    game.step(["s","d","w","a"][action])
            else:
                # print("intentional action")
                state_tensor = keras.ops.convert_to_tensor(state)
                state_tensor = keras.ops.expand_dims(state_tensor, 0)
                action_probs = model(state_tensor, training=False)
                action = keras.ops.argmax(action_probs[0]).numpy()
                try:
                    game.step(["s", "d", "w", "a"][action])
                except ValueError:
                    # print("initial move from model failed")
                    action = keras.ops.argsort(action_probs[0])[1].numpy()
                    game.step(["s","d","w","a"][action])
            new_state = get_model_inputs(game)

            epsilon -= epsilon_interval / epsilon_greedy_frames
            epsilon = max(epsilon, epsilon_min)

            done = game.game_over
            reward = game.score + (height - abs(new_state[8])) / height + (width - abs(new_state[9])) / width
            episode_reward += reward

            action_history.append(action)
            state_history.append(state)
            state_next_history.append(new_state)
            done_history.append(done)
            rewards_history.append(reward)
            if frame_count % update_after_actions == 0 and len(done_history) > batch_size:
                indices = np.random.choice(range(len(done_history)), size=batch_size)

                state_sample = np.array([state_history[i] for i in indices])
                state_next_sample = np.array([state_next_history[i] for i in indices])
                rewards_sample = [rewards_history[i] for i in indices]
                action_sample = [action_history[i] for i in indices]
                done_sample = keras.ops.convert_to_tensor(
                        [float(done_history[i]) for i in indices]
                        )

                future_rewards = model_target.predict(state_next_sample)

                updated_q_values = rewards_sample + gamma * keras.ops.amax(future_rewards, axis=1)
                updated_q_values = updated_q_values *(1 + done_sample) + done_sample
                # print(updated_q_values)

                masks = keras.ops.one_hot(action_sample, num_actions)

                with tf.GradientTape() as tape:
                    q_values = model(state_sample)
                    q_action = keras.ops.sum(keras.ops.multiply(q_values, masks), axis=1)
                    loss = loss_function(updated_q_values, q_action)

                grads = tape.gradient(loss, model.trainable_variables)
                optimizer.apply_gradients(zip(grads, model.trainable_variables))

            if frame_count % update_target_network == 0:
                model_target.set_weights(model.get_weights())
                template = "running reward: {:.2f} at episode {}, frame count {}"
                print(template.format(running_reward, episode_count, frame_count))

            if len(rewards_history) > max_memory_length:
                del rewards_history[:1]
                del state_history[:1]
                del action_history[:1]
                del done_history[:1]

            if done != 0:
                print(game.score)
                print(episode_frame_count)
                print(epsilon)
                print(done)
                break

        episode_reward_history.append(episode_reward)
        frame_count_history.append(game.score)
        if len(frame_count_history) > 15:
            rolling_average_frames_history.append(sum(frame_count_history[-15:]) / 15)
        # print(episode_reward)
        if len(episode_reward_history) > 100:
            del episode_reward_history[:1]
        running_reward = np.mean(episode_reward_history)

        episode_count += 1

        if running_reward > 4000:
            print(f"Solved at episode {episode_count}!")
            break

        if (max_episodes > 0 and episode_count >= max_episodes):
            print(f"Stopped at episode {episode_count}!")
            break
    plot.plot(range(len(rolling_average_frames_history)), rolling_average_frames_history)
    plot.show()


if __name__ == "__main__":
    train_snake(10, 10);
