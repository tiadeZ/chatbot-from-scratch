# chatbot-from-scratch

I made this project for nothing :p
This model inspired by gpt-2

## Files

- train.py: model and training code
- chatbot.py: chat with the trained model in the terminal
- training_data.txt: text and question/answer pairs used for training

## Setup

You need Python and PyTorch.

    pip install -r requirements.txt

A GPU is recommended. To use it you need a PyTorch version with CUDA, see https://pytorch.org for the install command. The code uses the GPU automatically if it finds one, otherwise it runs on the CPU, which is much slower.

## Usage

The model does not come pretrained, so train it first:

    python train.py

This creates checkpoint.pt. If you stop the training, running the same command again continues from the last saved checkpoint. Then start the chat:

    python chatbot.py

Type exit to quit. Conversations are saved to chat_history.txt.

## Training data

You can add your own examples to training_data.txt in this format:

    user: what is python
    assistant: Python is a general purpose programming language.

If you change the data, train the model again. The model is very small, so it mostly answers questions that look like the ones in the data.
