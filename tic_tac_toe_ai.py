import numpy as np
import random
from tensorflow.python.keras.models import Sequential
from tensorflow.python.keras.layers import Dense
from tensorflow.python.keras.utils.np_utils import to_categorical

# Game functions
def print_board(board):
    for i in range(3):
        print(f" {board[i*3]} | {board[i*3+1]} | {board[i*3+2]} ")
        if i < 2:
            print("-----------")

def check_winner(board):
    lines = [
        [0, 1, 2], [3, 4, 5], [6, 7, 8],  # Rows
        [0, 3, 6], [1, 4, 7], [2, 5, 8],  # Columns
        [0, 4, 8], [2, 4, 6]              # Diagonals
    ]
    for line in lines:
        if board[line[0]] == board[line[1]] == board[line[2]] != ' ':
            return board[line[0]]
    return None

def is_board_full(board):
    return ' ' not in board

def get_available_moves(board):
    return [i for i, cell in enumerate(board) if cell == ' ']

# Minimax algorithm
def minimax(board, is_maximizing):
    winner = check_winner(board)
    if winner == 'X': return 1, None
    if winner == 'O': return -1, None
    if is_board_full(board): return 0, None

    best_score = -float('inf') if is_maximizing else float('inf')
    best_moves = []
    
    for move in get_available_moves(board):
        new_board = board.copy()
        new_board[move] = 'X' if is_maximizing else 'O'
        score, _ = minimax(new_board, not is_maximizing)
        
        if is_maximizing:
            if score > best_score:
                best_score = score
                best_moves = [move]
            elif score == best_score:
                best_moves.append(move)
        else:
            if score < best_score:
                best_score = score
                best_moves = [move]
            elif score == best_score:
                best_moves.append(move)
    
    return best_score, random.choice(best_moves) if best_moves else None

# Generate training data
def generate_training_data(num_games):
    training_data = []
    for _ in range(num_games):
        board = [' '] * 9
        current_player = 'X'
        while True:
            winner = check_winner(board)
            if winner or is_board_full(board):
                break
            is_maximizing = current_player == 'X'
            _, move = minimax(board.copy(), is_maximizing)
            if move is None: break
            state = [1 if c == 'X' else -1 if c == 'O' else 0 for c in board]
            training_data.append((state, move))
            board[move] = current_player
            current_player = 'O' if current_player == 'X' else 'X'
    return training_data

# Build and train model
def build_model():
    model = Sequential([
        Dense(128, activation='relu', input_shape=(9,)),
        Dense(128, activation='relu'),
        Dense(9, activation='softmax')
    ])
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    return model

# AI move prediction
def ai_move(model, board):
    state = np.array([1 if c == 'X' else -1 if c == 'O' else 0 for c in board]).reshape(1, 9)
    probs = model.predict(state, verbose=0)[0]
    available_moves = get_available_moves(board)
    return max(available_moves, key=lambda m: probs[m])

# Game loop
def play_game(model):
    board = [' '] * 9
    current_player = 'X'
    while True:
        print("\nCurrent Board:")
        print_board(board)
        winner = check_winner(board)
        if winner:
            print(f"\n{'AI' if winner == 'X' else 'You'} win!")
            break
        if is_board_full(board):
            print("\nIt's a tie!")
            break
            
        if current_player == 'X':
            move = ai_move(model, board)
            print(f"\nAI plays at position {move}")
        else:
            available = get_available_moves(board)
            print("\nAvailable positions:", available)
            move = int(input("Your move (0-8): "))
            while move not in available:
                move = int(input("Invalid move! Try again: "))
        
        board[move] = current_player
        current_player = 'O' if current_player == 'X' else 'X'

# Main execution
if __name__ == "__main__":
    print("Generating training data...")
    train_data = generate_training_data(1000)
    X = np.array([x for x, y in train_data])
    y = to_categorical([y for x, y in train_data], num_classes=9)
    
    print("Training model...")
    model = build_model()
    model.fit(X, y, epochs=50, batch_size=32, verbose=1)
    
    print("\nTraining complete! Let's play!")
    play_game(model)