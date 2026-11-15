import numpy as np
import keras
import snake
import tensorflow as tf

# Configuration parameters for the whole setup
seed = 4
gamma = 0.99  # Discount factor for past rewards
epsilon = 1.0  # Epsilon greedy parameter
epsilon_min = 0.1  # Minimum epsilon greedy parameter
epsilon_max = 1.0  # Maximum epsilon greedy parameter
epsilon_interval = (
    epsilon_max - epsilon_min
)  # Rate at which to reduce chance of random action being taken
batch_size = 32  # Size of batch taken from replay buffer
max_steps_per_episode = 10000
max_episodes = 10  # Limit training episodes, will run until solved if smaller than 1


def make_snake_model():
    return keras.Sequential(
            [
                keras.layers.Dense(6),
                keras.layers.Dense(6, activation="relu"),
                keras.layers.Dense(6, activation="relu"),
                keras.layers.Dense(4, activation="linear")
                ]
            )

def get_model_inputs(state: snake.SnakeGame):
    result = []
    for direction in {(1,0), (0,1), (0, -1), (-1,0)}:
        pos = state.snake[0]
        found = False
        distance = 0
        while not found:
            pos = pos + direction
            distance += 1
            if (state.board[pos[0]][pos[1]] == 0):
                result.append(distance)
    food_distance = state.food - state.snake[0]
    result.append(food_distance[0])
    result.append(food_distance[1])
    return result




def train_snake(width: int, height: int):
    model = make_snake_model()
    optimizer = keras.optimizers.Adam(learning_rate=0.00025, clipnorm=1.0)
    action_history = []
    state_history = []
    state_next_history = []
    rewards_history = []
    done_history = []
    episode_reward_history = []
    running_reward = 0
    episode_count = 0
    frame_count = 0
    # Number of frames to take random action and observe output
    epsilon_random_frames = 50000
    # Number of frames for exploration
    epsilon_greedy_frames = 1000000.0
    # Maximum replay length
    # Note: The Deepmind paper suggests 1000000 however this causes memory issues
    max_memory_length = 100000
    # Train the model after 4 actions
    update_after_actions = 4
    # How often to update the target network
    update_target_network = 10000
    # Using huber loss for stability
    loss_function = keras.losses.Huber()

    done = 0
    while done == 0:
        game = snake.SnakeGame(width=width, height=height)
        state_history.append(get_model_inputs(game))
        episode_reward = 0
        for timestep in range(1, max_steps_per_episode):
            frame_count += 1

            if frame_count < epsilon_random_frames or epsilon > np.random.rand(1)[0]:
                action = np.random.choice(num_actions)
            else:
                state = get_model_inputs(game)
                state_tensor = keras.ops.convert_to_tensor(state)
                action_probs = model(state_tensor, training=False)
                action = keras.ops.argmax(action_probs[0]).numpy()
            epsilon -= epsilon_interval / epsilon_greedy_frames
            epsilon = max(epsilon, epsilon_min)

            try:
                game.step(["w","d","s","a"][action])
            except ValueError:
                action = keras.ops.argsort(action_probs[0])[1].numpy()
                game.step(["w","d","s","a"][action])
            done = game.game_over
            reward = game.score
            episode_reward += reward

            action_history.append(action)
            state_history.append(get_model_inputs(game))
            done_history.append(done)
            rewards_history.append(reward)
            if len(done_history) > batch_size:
                indices = np.random.choice(range(len(done_history)), size=batch_size)

                state_sample = np.array([state_history[i] for i in indices])
                state_next_sample = np.array([state_history[i + 1] for i in indices])
                rewards_sample = [rewards_history[i] for i in indices]
                action_sample = [action_history[i] for i in indices]
                done_sample = keras.ops.convert_to_tensor(
                        [float(done_history[i]) for i in indices]
                        )

                updated_q_values = rewards_sample * (1 + done_sample) + done_sample

                masks = keras.ops.one_hot(action_sample, num_actions)

                with tf.GradientTape() as tape:
                    q_values = model(state_sample)
                    q_action = keras.ops.sum(keras.ops.multiply(q_values, masks), axis=1)
                    loss = loss_function(updated_q_values)

                grads = tape.gradient(loss, model.trainable_variables)
                optimizer.apply_gradients(zip(grads, model.trainable_variables))


            if len(rewards_history) > max_memory_length:
                del rewards_history[:1]
                del state_history[:1]
                del action_history[:1]
                del done_history[:1]
