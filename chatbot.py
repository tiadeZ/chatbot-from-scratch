import os

import torch

from train import LanguageModel, checkpoint_file, decode, device, encode, stoi

history_file = "chat_history.txt"
max_new_tokens = 160
temperature = 0.3
top_k = 5


def load_model():
    if not os.path.exists(checkpoint_file):
        raise SystemExit("no checkpoint found, run train.py first")

    checkpoint = torch.load(checkpoint_file, map_location=device, weights_only=False)

    if checkpoint["config"]["chars"] != sorted(stoi):
        raise SystemExit("checkpoint does not match training_data.txt, run train.py again")

    model = LanguageModel().to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model


@torch.no_grad()
def generate_response(model, user_input):
    user_input = "".join(c for c in user_input if c in stoi)
    prompt = f"user: {user_input}\nassistant:"
    context = torch.tensor([encode(prompt)], dtype=torch.long, device=device)

    output = model.generate(context, max_new_tokens, temperature=temperature, top_k=top_k)
    response = decode(output[0].tolist())[len(prompt):]

    for stop in ("\n", "user:"):
        response = response.split(stop)[0]

    return response.strip()


def main():
    model = load_model()
    print("chat with Bilge started, type 'exit' to quit\n")

    while True:
        try:
            user_input = input("user: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if not user_input:
            continue

        if user_input.lower() in ("exit", "quit"):
            break

        response = generate_response(model, user_input) or "I don't know that yet."
        print(f"assistant: {response}\n")

        with open(history_file, "a", encoding="utf-8") as f:
            f.write(f"user: {user_input}\nassistant: {response}\n")


if __name__ == "__main__":
    main()
