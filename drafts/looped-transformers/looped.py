"""Turn a stack of transformer layers into a looped one, and train it. Needs PyTorch."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class Looped(nn.Module):
    """Runs layers[start:stop] several times. Every layer must map (batch, words, width) to itself."""

    def __init__(self, embed, layers, norm, head, start, stop, reread=0.5):
        super().__init__()
        if not 0 <= start < stop <= len(layers):
            raise ValueError("choose 0 <= start < stop <= number of layers")
        self.embed, self.norm, self.head = embed, norm, head
        self.prelude = nn.ModuleList(layers[:start])
        self.core = nn.ModuleList(layers[start:stop])
        self.coda = nn.ModuleList(layers[stop:])
        # One learned number: the share of the prelude's output that each extra pass reads again.
        self.mix = nn.Parameter(torch.logit(torch.tensor(float(reread))))

    def forward(self, words, passes=4, learn_from=None):
        """Return the scores after every pass. learn_from=k sends gradients through the last k only."""
        if passes < 1:
            raise ValueError("passes must be at least 1")
        first = self.embed(words)
        for layer in self.prelude:
            first = layer(first)
        state, scores = first, []
        for t in range(passes):
            if learn_from and t == passes - learn_from:
                state = state.detach()
            share = torch.sigmoid(self.mix)
            state = first if t == 0 else share * first + (1 - share) * state
            for layer in self.core:
                state = layer(state)
            out = state
            for layer in self.coda:
                out = layer(out)
            scores.append(self.head(self.norm(out)))
        return scores


def sft_loss(scores, targets, every=False):
    """Error after the last pass, or averaged over all passes. Targets of -100 are skipped."""
    scores = scores if every else scores[-1:]
    return sum(F.cross_entropy(s.flatten(0, 1), targets.flatten()) for s in scores) / len(scores)


def rl_loss(scores, answers, rewards):
    """REINFORCE with the average reward as the baseline.

    answers and rewards have shape (batch, words, samples). Sample the answers from scores[-1]
    of a run with the same number of passes as this one.
    """
    logp = scores[-1].log_softmax(-1).gather(-1, answers)
    advantage = rewards - rewards.mean(-1, keepdim=True)
    return -(advantage * logp).mean()


def train_step(model, optimizer, words, targets, most=8, learn_from=None, every=False):
    """One supervised step with a random number of passes."""
    passes = int(torch.randint(1, most + 1, ()))
    loss = sft_loss(model(words, passes, learn_from), targets, every)
    optimizer.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    return loss.item()


@torch.no_grad()
def think(model, words, most=8):
    """Add passes until no answer changes. Returns the answers and the number of passes used."""
    before = None
    for passes in range(1, most + 1):
        # Clear but wasteful: keep the state between passes in real use.
        now = model(words, passes)[-1].argmax(-1)
        if before is not None and torch.equal(now, before):
            break
        before = now
    return now, passes
