"""Caption decoding: greedy, beam search and nucleus sampling."""

import torch


@torch.no_grad()
def _decode_stepwise(model, embeddings, eos_token_id, max_new_tokens, select):
    model.eval()
    sequences, finished = [[] for _ in embeddings], [False] * len(embeddings)
    inputs = model.mapper(embeddings)
    for _ in range(max_new_tokens):
        # The whole sequence is read again: no key/value cache, captions are short.
        next_tokens = select(model.gpt2(inputs_embeds=inputs).logits[:, -1])
        for row, token in enumerate(next_tokens.tolist()):
            finished[row] = finished[row] or token == eos_token_id
            if not finished[row]:
                sequences[row].append(token)
        if all(finished):
            break
        inputs = torch.cat([inputs, model.embed_tokens(next_tokens).unsqueeze(1)], dim=1)
    return sequences


def greedy_decode(model, embeddings, eos_token_id, max_new_tokens):
    return _decode_stepwise(model, embeddings, eos_token_id, max_new_tokens, lambda x: x.argmax(-1))


def _beam_search_one(model, prefix, eos_token_id, max_new_tokens, beam_size, length_penalty):
    live, done = [((), 0.0)], []  # (tokens, log-probability) and (tokens, score)
    for _ in range(max_new_tokens):
        tokens = torch.tensor([beam for beam, _ in live], device=prefix.device).long()
        inputs = torch.cat([prefix.expand(len(live), -1, -1), model.embed_tokens(tokens)], dim=1)
        log_probs = torch.log_softmax(model.gpt2(inputs_embeds=inputs).logits[:, -1], dim=-1)
        totals = log_probs.new_tensor([total for _, total in live])
        candidates = (totals.unsqueeze(1) + log_probs).flatten()
        best = torch.topk(candidates, min(beam_size, candidates.numel()))
        next_live = []
        for total, index in zip(best.values.tolist(), best.indices.tolist(), strict=True):
            beam, token = live[index // log_probs.shape[1]][0], index % log_probs.shape[1]
            if token == eos_token_id:  # set aside: the search narrows as captions end
                done.append((beam, total / (len(beam) + 1) ** length_penalty))
                beam_size -= 1
            else:
                next_live.append(((*beam, token), total))
        live = next_live
        if not live:
            break
    done += [(beam, total / max(len(beam), 1) ** length_penalty) for beam, total in live]
    return list(max(done, key=lambda item: item[1])[0])


@torch.no_grad()
def beam_search(model, embeddings, eos_token_id, max_new_tokens, beam_size=5, length_penalty=1.0):
    model.eval()
    options = (eos_token_id, max_new_tokens, beam_size, length_penalty)
    return [_beam_search_one(model, prefix, *options) for prefix in model.mapper(embeddings)]


def nucleus_probabilities(logits, top_p, temperature=1.0):
    """Keep the smallest set of most likely tokens whose total probability reaches `top_p`."""
    probabilities = torch.softmax(logits / temperature, dim=-1)
    ordered, order = probabilities.sort(dim=-1, descending=True)
    mass_before = ordered.cumsum(dim=-1) - ordered
    ordered = ordered.masked_fill(mass_before >= top_p, 0.0)
    kept = torch.zeros_like(probabilities).scatter(-1, order, ordered)
    return kept / kept.sum(dim=-1, keepdim=True)


def nucleus_sample(model, embeddings, eos_token_id, max_new_tokens, top_p, temperature, generator):
    def select(logits):
        # Sampling happens on CPU so that one generator works on every device.
        probabilities = nucleus_probabilities(logits, top_p, temperature).cpu()
        return torch.multinomial(probabilities, 1, generator=generator)[:, 0].to(logits.device)

    return _decode_stepwise(model, embeddings, eos_token_id, max_new_tokens, select)


def generate(model, embeddings, cfg, eos_token_id, generator=None):
    common = (model, embeddings, eos_token_id, cfg["max_new_tokens"])
    if cfg["strategy"] == "greedy":
        return greedy_decode(*common)
    if cfg["strategy"] == "beam":
        return beam_search(*common, cfg["beam_size"], cfg["length_penalty"])
    return nucleus_sample(*common, cfg["top_p"], cfg["temperature"], generator)
