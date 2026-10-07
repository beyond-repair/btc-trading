"""Historical sketch. Not imported by CI. Not a live trading system.

Sweep-261: a third-party API credential previously assigned in this file was
removed from HEAD. The value remains in git history. Rotate and revoke it.
Do not restore it. Network and training code run only under __main__.
"""

import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from keras.models import Sequential
from keras.layers import Dense
import requests
import gym
from stable_baselines3 import PPO


def main() -> None:
    # Historical filename. On-disk file is BTC-USD.csv, not btc_prices.csv.
    data = pd.read_csv("btc_prices.csv")

    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_data = scaler.fit_transform(data[["Close"]])

    X = []
    y = []
    window_size = 30
    for i in range(window_size, len(data)):
        X.append(scaled_data[i - window_size:i, 0])
        y.append(scaled_data[i, 0])
    X, y = np.array(X), np.array(y)  # historical: numpy was never imported
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = Sequential()
    model.add(Dense(units=50, activation="relu", input_dim=window_size))
    model.add(Dense(units=50, activation="relu"))
    model.add(Dense(units=1))
    model.compile(optimizer="adam", loss="mean_squared_error")
    model.fit(X_train, y_train, epochs=100, batch_size=32)
    mse = model.evaluate(X_test, y_test)
    print("Mean Squared Error:", mse)

    last_day_prices = data["Close"].tail(window_size).values
    last_day_scaled = scaler.transform(last_day_prices.reshape(-1, 1))
    next_day_scaled = model.predict(last_day_scaled.reshape(1, -1))
    next_day_price = scaler.inverse_transform(next_day_scaled)
    print("Predicted BTC Price for the Next Day:", next_day_price)

    # Credential removed from HEAD. Set COINAPI_KEY only in an operator environment.
    import os

    api_key = os.environ.get("COINAPI_KEY", "")
    if not api_key:
        print("COINAPI_KEY unset; skipping historical CoinAPI request")
    else:
        endpoint = "https://rest.coinapi.io/v1/ohlcv/BTC/USD/history"
        params = {"period_id": "1DAY", "limit": 10}
        headers = {"X-CoinAPI-Key": api_key}
        response = requests.get(endpoint, params=params, headers=headers, timeout=30)
        if response.status_code == 200:
            payload = response.json()
            for item in payload:
                print(
                    item.get("time_period_start"),
                    item.get("price_open"),
                    item.get("price_close"),
                )
        else:
            print(f"Error: {response.status_code}")

    class TradingEnvironment(gym.Env):
        def __init__(self, series):
            super().__init__()
            self.data = series
            self.action_space = gym.spaces.Discrete(3)
            self.observation_space = gym.spaces.Box(
                low=0, high=1, shape=(window_size,), dtype=float
            )
            self.current_step = window_size

        def reset(self):
            self.current_step = window_size
            return self._get_observation()

        def step(self, action):
            if self.current_step >= len(self.data):
                return self._get_observation(), 0, True, {}
            current_price = self.data[self.current_step - 1]
            next_price = self.data[self.current_step]
            reward = 0
            self.current_step += 1
            return self._get_observation(), reward, False, {}

        def _get_observation(self):
            return self.data[self.current_step - window_size : self.current_step]

    env = TradingEnvironment(data["Close"].values)
    agent = PPO("MlpPolicy", env, verbose=1)
    agent.learn(total_timesteps=10000)
    agent.save("ppo_trained_model")
    loaded_model = PPO.load("ppo_trained_model")
    obs = env.reset()
    done = False
    while not done:
        action, _ = loaded_model.predict(obs)
        obs, reward, done, _ = env.step(action)
    env.close()


if __name__ == "__main__":
    main()
