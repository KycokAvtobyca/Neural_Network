from random import uniform
import math
import random

class Neuron:
    def __init__(self, n_inputs: int):
        self._ws = [uniform(-0.5, 0.5) for _ in range(n_inputs)]
        self._bias = uniform(-0.5, 0.5)
        self._last_inputs = None
        self._last_output = None
        self._last_z = None
    
    def forward(self, xs):
        """Прямой проход через нейрон"""
        if len(xs) != len(self._ws):
            raise ValueError(f"Количество входов {len(xs)} не совпадает с количеством весов {len(self._ws)}")
        
        self._last_inputs = xs
        self._last_z = self.summator(xs, self._ws) + self._bias
        self._last_output = self.activate(self._last_z)
        return self._last_output

    @staticmethod
    def summator(xs, ws):
        return sum(x * w for x, w in zip(xs, ws))

    def activate(self, z):
        """Сигмоидная функция активации"""
        if z < -100:
            return 0.0
        elif z > 100:
            return 1.0
        return 1 / (1 + math.exp(-z))
    
    def activate_derivative(self, z):
        """Производная сигмоидной функции"""
        if z < -100 or z > 100:
            return 0.0
        sigmoid = self.activate(z)
        return sigmoid * (1 - sigmoid)
    
    def backward(self, error, learning_rate):
        """Обратное распространение для одного нейрона"""
        delta = error * self.activate_derivative(self._last_z)
        
        for i in range(len(self._ws)):
            self._ws[i] += learning_rate * delta * self._last_inputs[i]
        
        self._bias += learning_rate * delta
        
        gradients = [delta * w for w in self._ws]
        return gradients

class NeuronLayer:
    def __init__(self, n_neurons: int, n_inputs: int):
        self._neurons = [Neuron(n_inputs) for _ in range(n_neurons)]
        self._outputs = []
        self._last_inputs = None

    def forward(self, xs):
        """Прямой проход через слой"""
        self._last_inputs = xs
        self._outputs = [neuron.forward(xs) for neuron in self._neurons]
        return self._outputs
    
    def backward(self, errors, learning_rate):
        """Обратное распространение для слоя"""
        if len(errors) != len(self._neurons):
            raise ValueError("Количество ошибок не совпадает с количеством нейронов")
        
        layer_gradients = [0.0] * len(self._last_inputs)
        
        for i, neuron in enumerate(self._neurons):
            gradients = neuron.backward(errors[i], learning_rate)
            for j in range(len(gradients)):
                layer_gradients[j] += gradients[j]
        
        return layer_gradients
    
    @property
    def outputs(self):
        return self._outputs

class NeuralNetwork:
    def __init__(self):
        self.n_inputs = 100
        self.hidden_layer1 = NeuronLayer(64, self.n_inputs)
        self.hidden_layer2 = NeuronLayer(32, 64)
        self.output_layer = NeuronLayer(3, 32)
        self._last_output = None
    
    def matrix_to_vector(self, matrix):
        """Преобразует матрицу в одномерный вектор"""
        vector = []
        for row in matrix:
            vector.extend(row)
        return vector

    def forward(self, matrix):
        """Полный прямой проход через сеть"""
        xs = self.matrix_to_vector(matrix)
        hidden1_output = self.hidden_layer1.forward(xs)
        hidden2_output = self.hidden_layer2.forward(hidden1_output)
        self._last_output = self.output_layer.forward(hidden2_output)
        return self._last_output

    def backward(self, target, learning_rate=0.1):
        """Обратное распространение ошибки"""
        if self._last_output is None:
            raise ValueError("Сначала выполните прямой проход")
        
        output_errors = [target[i] - self._last_output[i] for i in range(len(target))]
        
        hidden2_errors = self.output_layer.backward(output_errors, learning_rate)
        
        hidden1_errors = self.hidden_layer2.backward(hidden2_errors, learning_rate)
        
        self.hidden_layer1.backward(hidden1_errors, learning_rate)
    
    def train(self, training_data, epochs=1000, learning_rate=0.1):
        """Обучение нейросети на тренировочных данных"""
        for epoch in range(epochs):
            total_error = 0
            for matrix, target in training_data:
                output = self.forward(matrix)
                
                error = sum((target[i] - output[i]) ** 2 for i in range(len(target))) / len(target)
                total_error += error
                
                self.backward(target, learning_rate)
            
            if epoch % 100 == 0:
                print(f"Эпоха {epoch}, Средняя ошибка: {total_error / len(training_data):.4f}")

def create_training_data():
    """Создает тренировочные данные для трех фигур"""
    square = [
        [1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
        [1, 0, 0, 0, 0, 0, 0, 0, 0, 1],
        [1, 0, 0, 0, 0, 0, 0, 0, 0, 1],
        [1, 0, 0, 0, 0, 0, 0, 0, 0, 1],
        [1, 0, 0, 0, 0, 0, 0, 0, 0, 1],
        [1, 0, 0, 0, 0, 0, 0, 0, 0, 1],
        [1, 0, 0, 0, 0, 0, 0, 0, 0, 1],
        [1, 0, 0, 0, 0, 0, 0, 0, 0, 1],
        [1, 0, 0, 0, 0, 0, 0, 0, 0, 1],
        [1, 1, 1, 1, 1, 1, 1, 1, 1, 1]
    ]
    
    circle = [
        [0, 0, 1, 1, 1, 1, 1, 1, 0, 0],
        [0, 1, 0, 0, 0, 0, 0, 0, 1, 0],
        [1, 0, 0, 0, 0, 0, 0, 0, 0, 1],
        [1, 0, 0, 0, 0, 0, 0, 0, 0, 1],
        [1, 0, 0, 0, 0, 0, 0, 0, 0, 1],
        [1, 0, 0, 0, 0, 0, 0, 0, 0, 1],
        [1, 0, 0, 0, 0, 0, 0, 0, 0, 1],
        [1, 0, 0, 0, 0, 0, 0, 0, 0, 1],
        [0, 1, 0, 0, 0, 0, 0, 0, 1, 0],
        [0, 0, 1, 1, 1, 1, 1, 1, 0, 0]
    ]
    
    triangle = [
        [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 1, 1, 0, 0, 0, 0],
        [0, 0, 0, 1, 1, 1, 1, 0, 0, 0],
        [0, 0, 1, 1, 1, 1, 1, 1, 0, 0],
        [0, 1, 1, 1, 1, 1, 1, 1, 1, 0],
        [1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
        [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    ]
    
    # [1, 0, 0] - квадрат, [0, 1, 0] - круг, [0, 0, 1] - треугольник
    return [
        (square, [1, 0, 0]),
        (circle, [0, 1, 0]),
        (triangle, [0, 0, 1])
    ]

def add_noise(matrix, noise_level=0.1):
    """Добавляет шум к матрице для создания вариаций"""
    noisy_matrix = []
    for row in matrix:
        noisy_row = []
        for val in row:
            if random.random() < noise_level:
                noisy_row.append(1 - val)
            else:
                noisy_row.append(val)
        noisy_matrix.append(noisy_row)
    return noisy_matrix

if __name__ == '__main__':
    network = NeuralNetwork()
    
    training_data = create_training_data()
    
    augmented_data = []
    for matrix, target in training_data:
        augmented_data.append((matrix, target))
        for _ in range(2):
            noisy_matrix = add_noise(matrix, noise_level=0.05)
            augmented_data.append((noisy_matrix, target))
    
    print("Начинаем обучение...")
    network.train(augmented_data, epochs=100, learning_rate=0.1)
    
    print("\nТестирование после обучения:")
    shapes = ["Квадрат", "Круг", "Треугольник"]
    
    test_cases = create_training_data()
    for i, (matrix, target) in enumerate(test_cases):
        output = network.forward(matrix)
        max_index = output.index(max(output))
        print(f"{shapes[i]}: выход {output}, распознан как '{shapes[max_index]}'")

    print("\nТестирование на зашумленных данных:")
    test_matrix = add_noise(test_cases[0][0], noise_level=0.1)
    output = network.forward(test_matrix)
    max_index = output.index(max(output))
    print(f"Зашумленный квадрат: выход {output}, распознан как '{shapes[max_index]}'")