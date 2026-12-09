import numpy as np
import keras
from snake import SnakeGame, directions
import tensorflow as tf
import matplotlib.pyplot as plot
import os
import time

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
max_episodes = 1500  # Limit training episodes, will run until solved if smaller than 1
num_actions = 4

# only edit echo_grid_size, which is the distance in each direction the snake "sees"
echo_grid_size = 2
echo_width = echo_grid_size * 2 + 1
grid_item_options = 5


def make_snake_model():
    return keras.Sequential(
            [
                keras.Input(shape = (echo_width, echo_width, grid_item_options + 3)),
                keras.layers.Dense(64, activation="relu"),
                keras.layers.Dense(64, activation="relu"),
                keras.layers.Dense(64, activation="relu"),
                keras.layers.Flatten(),
                keras.layers.Dense(64, activation="relu"),
                keras.layers.Dense(num_actions, activation="linear")
                ]
            )
def get_state_info(state: SnakeGame):
    result = []
    search_directions = [(1,0), (0,1), (-1,0), (0, -1)]
    for direction in search_directions:
        if (direction[0] * -1, direction[1] * -1) == directions[state.direction]:
            result.append([1, 0, 0, 1])
        else:
            pos = state.snake[0]
            found = False
            distance = 0
            while not found:
                pos = (pos[0] + direction[0], pos[1] + direction[1])
                distance += 1
                currentvalue = state.board[pos[0]][pos[1]]
                if (currentvalue == 2):
                    result.append([distance, 1, 0, 0])
                    found = True 
                if (currentvalue == 3):
                    result.append([distance, 0, 1, 0])
                    found = True
    food_distance = (state.food[0] - state.snake[0][0], state.food[1] - state.snake[0][1])
    tail_distance = (state.snake[-1][0] - state.snake[0][0], state.snake[-1][1] - state.snake[0][1])
    result.append([food_distance[0], food_distance[1], tail_distance[0], tail_distance[1]])
    return result

def get_model_inputs(state: SnakeGame):
    result = np.empty((echo_width, echo_width, grid_item_options + 3), dtype = np.float32)
    result.fill(0)
    head_pos = state.snake[0]
    for i in range(echo_width):
        y = head_pos[0] - echo_grid_size + i
        for j in range(echo_width):
            x = head_pos[1] - echo_grid_size + j
            spot = 0
            if x >= 0 and y >= 0 and x < state.width and y < state.height:
                spot = state.board[y, x]
            result[i, j, spot] = 1
    big_grid_width = state.width // (echo_width * 2)
    big_grid_height = state.height // (echo_width * 2)
    for i in range(echo_width):
        y_init = head_pos[0] + ((big_grid_height * 2 + 1) * (i - (echo_width + 1)))
        y_slice = (max(y_init - big_grid_height, 0), min(y_init + big_grid_height, state.height))
        for j in range(echo_width):
            x_init = head_pos[1] + ((big_grid_width * 2 + 1) * (j - (echo_width + 1)))
            x_slice = (max(x_init - big_grid_width, 0), min(x_init + big_grid_width, state.width))
            grid_slice = state.board[y_slice[0]:y_slice[1], x_slice[0]:x_slice[1]]
            wall_count = np.count_nonzero(grid_slice >= 2)
            apple_count = np.count_nonzero(grid_slice == 1)
            result[i,j,grid_item_options] = wall_count
            result[i,j,grid_item_options + 1] = apple_count
            result[0:5, 0:4, grid_item_options + 2] = get_state_info(state)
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
    update_target_network = 1000
    # Using huber loss for stability
    loss_function = keras.losses.Huber()
    frame_count_history = []
    rolling_average_frames_history = []
    game_score_history = []
    rolling_average_score_history = []

    while True:
        game = SnakeGame(width=width, height=height)
        episode_reward = 0
        episode_frame_count = 0
        score = 0
        frames_since_score = 0
        for timestep in range(1, max_steps_per_episode):
            # print(game.render())
            done = 0
            frame_count += 1
            episode_frame_count += 1
            frames_since_score += 1

            action = -1
            state = get_model_inputs(game)
            state_info = get_state_info(game)
            # print(state)
            # print(game.render())
            if frame_count < epsilon_random_frames or epsilon > np.random.rand(1)[0]:
                action = np.random.choice(num_actions)
                # print(action)
                # print(game.direction)
                # while [(-1,0), (0,-1), (1,0), (0, 1)][action] == directions[game.direction]:
                while state_info[action][0] == 1:
                    if np.random.rand(1)[0] < epsilon ** 2:
                        break;
                    else:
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
                game.step(["s", "d", "w", "a"][action])
            new_state = get_model_inputs(game)
            state_info = get_state_info(game)

            epsilon -= epsilon_interval / epsilon_greedy_frames
            epsilon = max(epsilon, epsilon_min)

            if game.score > score:
                frames_since_score = 0
            if (done == 0):
                done = game.game_over
            # reward = (game.score + (height - abs(state_info[4][0])) / (height * 2) + (width - abs(state_info[4][1])) / (width * 2))
            reward = game.score - score
            episode_reward += reward
            score = game.score

            action_history.append(action)
            state_history.append(state)
            state_next_history.append(new_state)
            done_history.append(done)
            rewards_history.append(reward)
            
            # if (epsilon < 0.11):
            #     print(game.render())
            #     print(new_state)
            #     print(game.direction)
            if frame_count % update_after_actions == 0 and len(done_history) > batch_size:
                indices = np.random.choice(range(len(done_history)), size=batch_size)

                state_sample = np.array([state_history[i] for i in indices])
                state_next_sample = np.array([state_next_history[i] for i in indices])
                rewards_sample = [rewards_history[i] for i in indices]
                action_sample = [action_history[i] for i in indices]
                done_sample = keras.ops.convert_to_tensor(
                        [float(done_history[i]) for i in indices]
                        )

                future_rewards = model_target.predict(state_next_sample, verbose=0)

                # print("rewards")
                # print(rewards_sample)
                updated_q_values = rewards_sample + gamma * keras.ops.amax(future_rewards)
                # print(done_sample)
                # print(updated_q_values)
                updated_q_values = updated_q_values * (1 + done_sample) + done_sample
                # print(updated_q_values)

                masks = keras.ops.one_hot(action_sample, num_actions)

                with tf.GradientTape() as tape:
                    q_values = model(state_sample)
                    q_action = keras.ops.sum(keras.ops.multiply(q_values, masks), axis=1)
                    # print(q_values)
                    # print(q_action)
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
                print(game.render())
                print(game.score)
                print(episode_frame_count)
                print(epsilon)
                break

        episode_reward_history.append(episode_reward)
        frame_count_history.append(episode_frame_count)
        game_score_history.append(game.score)
        if len(game_score_history) > 15:
            rolling_average_score_history.append(sum(game_score_history[-15:]) / 15)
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
    plot.plot(range(len(rolling_average_score_history)), rolling_average_score_history)
    plot.show()
    plot.plot(range(len(rolling_average_frames_history)), rolling_average_frames_history)
    plot.show()


if __name__ == "__main__":
    train_snake(10, 10);
