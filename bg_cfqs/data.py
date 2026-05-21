import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, MinMaxScaler


def ensure_15_values(x):
    if len(x) < 15:
        avg_value = np.mean(x)
        x.extend([avg_value] * (15 - len(x)))
    return x


def assign_chunk(timestamp):
    second = timestamp.second
    minute = timestamp.minute
    hour = timestamp.hour
    month = timestamp.month
    day = timestamp.day

    if 12 <= second < 27:
        return f"{month:02d}-{day:02d}-{hour:02d}:{minute:02d}:12-26"
    if 27 <= second < 42:
        return f"{month:02d}-{day:02d}-{hour:02d}:{minute:02d}:27-41"
    if 42 <= second < 57:
        return f"{month:02d}-{day:02d}-{hour:02d}:{minute:02d}:42-56"
    return f"{month:02d}-{day:02d}-{hour:02d}:{minute:02d}:57-12"


def inverse_transform_target(values, scaler):
    values = np.asarray(values, dtype=np.float32)
    reshaped = values.reshape(-1, 1)
    return scaler.inverse_transform(reshaped).reshape(values.shape)


def visualize_predictions(epoch, X_seq_tp, y_seq, outputs, folder_path):
    x_seq_tp_flat = np.asarray(X_seq_tp).flatten()
    y_seq_flat = np.asarray(y_seq).flatten()
    outputs_flat = np.asarray(outputs).flatten()

    plt.figure(figsize=(12, 6))
    plt.plot(
        np.concatenate((x_seq_tp_flat, outputs_flat)),
        label='Predicted Throughput',
        color='red',
    )
    plt.plot(
        np.concatenate((x_seq_tp_flat, y_seq_flat)),
        label='True Throughput',
        color='blue',
    )
    plt.xlabel('Time Steps')
    plt.ylabel('Throughput')
    plt.legend()
    plt.title(f'Epoch {epoch} Predictions')
    plt.savefig(f'{folder_path}/pics/epoch_{epoch}.png')
    plt.close()


def plot_and_save_losses(epoch, train_losses, val_losses, val_maes, folder_path):
    plt.figure(figsize=(10, 5))
    plt.plot(train_losses, label='Training Loss')
    plt.plot(val_losses, label='Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.title(f'Training and Validation Loss up to Epoch {epoch}')
    plt.savefig(f'{folder_path}/loss_train_test.png')
    plt.close()

    plt.figure(figsize=(10, 5))
    plt.plot(val_maes, label='Validation MAE')
    plt.xlabel('Epoch')
    plt.ylabel('MAE')
    plt.legend()
    plt.title(f'MAE Loss up to Epoch {epoch}, Best MAE: {min(val_maes):.2f}')
    plt.savefig(f'{folder_path}/loss_MAE.png')
    plt.close()

    np.save(f'{folder_path}/train_losses.npy', np.asarray(train_losses))
    np.save(f'{folder_path}/val_losses.npy', np.asarray(val_losses))
    np.save(f'{folder_path}/val_maes.npy', np.asarray(val_maes))


def save_best_model(model, best_val_mae, val_mae, folder_path, mae_all, model_name='task'):
    if val_mae < best_val_mae:
        best_val_mae = val_mae
        model.save(folder_path + f'/models/{model_name}.pkl')
        np.save(folder_path + f'/models/mae_all.npy', mae_all)
        print(f'Model saved with MAE {val_mae:.4f}')
    return best_val_mae


def save_feature_importance(feature_names, importances, folder_path, top_k=30):
    feature_importance = pd.DataFrame(
        {'feature': feature_names, 'importance': importances}
    ).sort_values(by='importance', ascending=False)
    feature_importance.to_csv(folder_path + '/models/feature_importance.csv', index=False)

    top_features = feature_importance.head(top_k).iloc[::-1]
    plt.figure(figsize=(12, max(6, len(top_features) * 0.3)))
    plt.barh(top_features['feature'], top_features['importance'])
    plt.xlabel('Importance')
    plt.ylabel('Feature')
    plt.title(f'Top {len(top_features)} XGBoost Feature Importances')
    plt.tight_layout()
    plt.savefig(folder_path + '/models/feature_importance.png')
    plt.close()


class SatelliteSequenceDataset_Continous:
    def __init__(
        self,
        traces,
        input_len=3,
        output_len=15,
        step_len=10,
        columns=None,
        object='throughput',
        scalers=None,
        fit_scalers=True,
    ):
        self.raw_traces = traces.reset_index(drop=True).copy()
        self.traces = traces.reset_index(drop=True).copy()
        self.input_len = input_len
        self.step_len = step_len
        self.output_len = output_len
        self.object = object
        self.columns = columns or []

        if scalers is None:
            self.scalers = {col: MinMaxScaler() for col in self.columns}
            self.scalers[self.object] = MinMaxScaler()
        else:
            self.scalers = scalers

        for col in self.columns:
            if fit_scalers:
                self.traces[col] = self.scalers[col].fit_transform(self.traces[[col]])
            else:
                self.traces[col] = self.scalers[col].transform(self.traces[[col]])

        if fit_scalers:
            self.traces[self.object] = self.scalers[self.object].fit_transform(self.traces[[self.object]])
        else:
            self.traces[self.object] = self.scalers[self.object].transform(self.traces[[self.object]])

        self.feature_names = self._build_feature_names()

    def __len__(self):
        return max(0, (len(self.traces) - self.input_len - self.output_len) // self.step_len)

    def __getitem__(self, idx):
        input_start = idx * self.step_len
        input_end = input_start + self.input_len
        output_start = input_end
        output_end = output_start + self.output_len

        X_seq_tp = self.traces.iloc[input_start:input_end][self.object].to_numpy(dtype=np.float32)
        if self.columns:
            X_seq_attr = np.array(
                [self.traces.iloc[input_start:input_end][col].to_numpy(dtype=np.float32) for col in self.columns]
            ).swapaxes(0, 1)
        else:
            X_seq_attr = np.zeros((self.input_len, 0), dtype=np.float32)
        y_seq = self.traces.iloc[output_start:output_end][self.object].to_numpy(dtype=np.float32)

        return X_seq_tp, X_seq_attr, y_seq

    def _build_feature_names(self):
        ordered_columns = [self.object] + list(self.columns)
        feature_names = []
        for step_idx in range(self.input_len):
            lag = self.input_len - step_idx
            for col in ordered_columns:
                feature_names.append(f'{col}_lag_{lag}')
        return feature_names

    def _build_output_time(self, idx):
        input_start = idx * self.step_len
        input_end = input_start + self.input_len
        if 't_s' not in self.raw_traces.columns:
            return np.arange(self.output_len, dtype=np.float32)

        start_time = int(self.raw_traces.iloc[input_end - 1]['t_s'])
        return ((start_time + 1 + np.arange(self.output_len)) % 15).astype(np.float32)

    def to_numpy(self, indices=None):
        if indices is None:
            indices = range(len(self))

        X_all = []
        y_all = []
        input_tp_all = []
        output_time_all = []
        for idx in indices:
            X_seq_tp, X_seq_attr, y_seq = self[idx]
            X_flat = np.concatenate((X_seq_tp.reshape(-1, 1), X_seq_attr), axis=1).reshape(-1)
            X_all.append(X_flat.astype(np.float32))
            y_all.append(y_seq.astype(np.float32))
            input_tp_all.append(X_seq_tp.astype(np.float32))
            output_time_all.append(self._build_output_time(idx))

        return (
            np.asarray(X_all, dtype=np.float32),
            np.asarray(y_all, dtype=np.float32),
            np.asarray(input_tp_all, dtype=np.float32),
            np.asarray(output_time_all, dtype=np.float32),
        )


def _prepare_dataframe(dataset_path):
    combined_df = pd.read_pickle(dataset_path).dropna().copy()
    print('Preparing data...')
    combined_df['t_s'] = (combined_df['timestamp'].dt.second - 12) % 15
    combined_df['t_d_of_w'] = combined_df['timestamp'].dt.dayofweek
    combined_df['t_minute'] = combined_df['timestamp'].dt.minute
    combined_df['t_hour'] = combined_df['hour']

    label_encoder = LabelEncoder()
    combined_df['sat_name'] = label_encoder.fit_transform(combined_df['sat_name'])

    selected_columns = [
        'timestamp',
        'throughput',
        'latency',
        'alt',
        'az',
        'distance',
        'sat_name',
        'n_candidates',
        'clouds',
        'pressure',
        'humidity',
        't_s',
        't_minute',
        't_hour',
        't_d_of_w',
    ]
    return combined_df, selected_columns


def _build_data_package(dataset, X, y, input_tp, output_time):
    return {
        'X': X,
        'y': y,
        'input_tp': input_tp,
        'output_time': output_time,
        'feature_names': dataset.feature_names,
        'target_scaler': dataset.scalers[dataset.object],
        'scalers': dataset.scalers,
    }


def get_data_loader(dataset_path, input_len, output_len, step_len, tr_batchsize, columns_to_exclude, shuffle=False):
    del tr_batchsize
    combined_df, selected_columns = _prepare_dataframe(dataset_path)

    if 'timestamp' not in columns_to_exclude:
        raise ValueError('For XGBoost, please exclude the raw timestamp column or convert it to numeric features first.')

    dataset = combined_df[selected_columns]
    selected_columns = [col for col in dataset.columns if col not in columns_to_exclude]
    feature_size = len(selected_columns)

    if 'all' in dataset_path:
        train_df = dataset[combined_df['location'].isin(['vic', 'osn'])].reset_index(drop=True)
        val_df = dataset[~combined_df['location'].isin(['vic', 'osn'])].reset_index(drop=True)

        train_dataset = SatelliteSequenceDataset_Continous(
            train_df,
            input_len=input_len,
            output_len=output_len,
            step_len=step_len,
            columns=selected_columns,
            fit_scalers=True,
        )
        val_dataset = SatelliteSequenceDataset_Continous(
            val_df,
            input_len=input_len,
            output_len=output_len,
            step_len=step_len,
            columns=selected_columns,
            scalers=train_dataset.scalers,
            fit_scalers=False,
        )

        train_X, train_y, train_input_tp, train_output_time = train_dataset.to_numpy()
        val_X, val_y, val_input_tp, val_output_time = val_dataset.to_numpy()
        satellite_dataset = train_dataset
    else:
        satellite_dataset = SatelliteSequenceDataset_Continous(
            dataset,
            input_len=input_len,
            output_len=output_len,
            step_len=step_len,
            columns=selected_columns,
            fit_scalers=True,
        )

        all_indices = np.arange(len(satellite_dataset))
        train_size = int(0.8 * len(satellite_dataset))

        if shuffle:
            rng = np.random.default_rng(42)
            rng.shuffle(all_indices)

        train_indices = all_indices[:train_size]
        val_indices = all_indices[train_size:]

        train_X, train_y, train_input_tp, train_output_time = satellite_dataset.to_numpy(train_indices)
        val_X, val_y, val_input_tp, val_output_time = satellite_dataset.to_numpy(val_indices)

    print('Number of Training Samples:', len(train_X))
    print('Number of Validation Samples:', len(val_X))

    train_data = _build_data_package(satellite_dataset, train_X, train_y, train_input_tp, train_output_time)
    val_data = _build_data_package(satellite_dataset, val_X, val_y, val_input_tp, val_output_time)
    return train_data, val_data, feature_size, satellite_dataset


def get_eval_data_loader(dataset_path, input_len, output_len, step_len, tr_batchsize, columns_to_exclude, scalers=None):
    del tr_batchsize
    combined_df, selected_columns = _prepare_dataframe(dataset_path)
    combined_df['chunk'] = combined_df['timestamp'].apply(assign_chunk)

    if 'timestamp' not in columns_to_exclude:
        raise ValueError('For XGBoost, please exclude the raw timestamp column or convert it to numeric features first.')

    dataset = combined_df[selected_columns]
    selected_columns = [col for col in dataset.columns if col not in columns_to_exclude]
    feature_size = len(selected_columns)

    satellite_dataset = SatelliteSequenceDataset_Continous(
        dataset,
        input_len=input_len,
        output_len=output_len,
        step_len=step_len,
        columns=selected_columns,
        scalers=scalers,
        fit_scalers=scalers is None,
    )

    train_size = int(0.8 * len(satellite_dataset))
    eval_indices = np.arange(train_size, len(satellite_dataset))
    eval_X, eval_y, eval_input_tp, eval_output_time = satellite_dataset.to_numpy(eval_indices)
    eval_data = _build_data_package(satellite_dataset, eval_X, eval_y, eval_input_tp, eval_output_time)
    print('Evaluation sample length:', len(eval_X))
    return eval_data, feature_size


if __name__ == '__main__':
    os.makedirs('.', exist_ok=True)
