import json
import random
import tomllib

import pytest

from weightspace.card import Card, Known, LayerCard, Network, from_dict, read, to_dict, write
from weightspace.problem import Problem

HEAD = 'name = "AE"\ntask = "reconstruction"\n'
LAYER = '[network]\nkind = "layers"\n[[network.layers]]\ntype = "linear"\nparams = "encoder.0"\n'
FULL = '''# An autoencoder.
name = "AE-FDD"
task = "reconstruction"          # classification, regression, reconstruction, other
description = "..."
inputs = ["XMEAS(1)", "..."]     # optional
evaluation = "fdd"               # optional
[network]
kind = "layers"                  # or "python", with entry = "network.py:build"
[[network.layers]]
type = "linear"
params = "encoder.0"             # prefix of its tensors: encoder.0.weight, encoder.0.bias
activation = "tanh"              # a name or a formula, see activations.py
source = "assumed"               # recognised, assumed or user
[[network.layers]]
type = "activation"
activation = "x * sigmoid(x)"
[[network.layers]]
type = "dropout"
'''


def fails(text, line, en, ca=""):
    with pytest.raises(Problem) as e:
        read(text)
    assert e.value.status == 422
    assert e.value.en.startswith(f"model.toml, line {line}: ") and en in e.value.en, e.value.en
    assert e.value.ca.startswith(f"model.toml, línia {line}: ") and ca in e.value.ca, e.value.ca


def test_reads_every_key():
    card = Card(name="AE-FDD", task="reconstruction", description="...", inputs=["XMEAS(1)", "..."], evaluation="fdd",
                network=Network(kind="layers", layers=[
                    LayerCard(type="linear", params="encoder.0", activation="tanh", source="assumed"),
                    LayerCard(type="activation", activation="x * sigmoid(x)"), LayerCard(type="dropout")]))
    assert read(FULL) == card and read("\ufeff" + FULL.replace("\n", "\r\n")) == card and read(write(card)) == card


def test_only_name_task_and_network_are_required():
    card = read(HEAD + '[network]\nkind = "python"\nentry = "network.py:build"\n')
    assert card == Card(name="AE", task="reconstruction", network=Network(kind="python", entry="network.py:build"))


@pytest.mark.parametrize("text,line,en,ca", [
    ("name = \"a\"\ntask = \n", 2, "not valid TOML", "no és TOML vàlid"),
    ('name = "a"\nname = "b"\n', 2, "not valid TOML", ""),
    ('name = "a"\ndescription = """\nnever closed\n\n', 3, "not valid TOML", ""),
    ("a = " + "[" * 5000, 1, "not valid TOML", ""),
    (HEAD + 'nmae = "a"\n' + LAYER, 3, "there is no key “nmae”. Did you mean “name”?", "Volies dir «name»?"),
    (HEAD + "zzz = 1\n" + LAYER, 3, "The valid ones are: name, task,", "Pots fer servir: name, task,"),
    (HEAD + LAYER + 'activaton = "tanh"\n', 8, "Did you mean “activation”?", ""),
    (HEAD + '[network]\nkind = "layers"\nlayer = []\n', 5, "Did you mean “layers”?", ""),
    (HEAD + LAYER + "[netwrk]\n", 8, "Did you mean “network”?", ""),
    ('name = 3\ntask = "other"\n' + LAYER, 1, "“name” must be a text.", "«name» ha de ser un text."),
    (HEAD + 'inputs = ["a", 2]\n' + LAYER, 3, "a list of texts", "una llista de textos"),
    (HEAD + "network = 1\n", 3, "“network” must be a table.", "una taula"),
    (HEAD + '[network]\nkind = "layers"\nlayers = [1]\n', 5, "a list of tables", "una llista de taules"),
    (HEAD, 1, "“network” is missing.", "falta «network»."),
    ('task = "other"\n' + LAYER, 1, "“name” is missing.", ""),
    ('name = ""\ntask = "other"\n' + LAYER, 1, "“name” is missing.", ""),
    (HEAD + "\n[network]\n", 4, "“kind” is missing.", ""),
    (HEAD + LAYER + "[[network.layers]]\nparams = \"a\"\n", 8, "“type” is missing.", ""),
    ('name = "a"\ntask = "regresion"\n' + LAYER, 2, "“task” cannot be “regresion”. Did you mean “regression”?", "Volies dir «regression»?"),
    (HEAD + '[network]\nkind = "onnx"\n', 4, "The valid ones are: layers, python, unknown.", ""),
    (HEAD + LAYER.replace('"linear"', '"liner"'), 6, "Did you mean “linear”?", ""),
    (HEAD + LAYER + 'source = "guessed"\n', 8, "“source” cannot be “guessed”", ""),
    (HEAD + LAYER + 'activation = "tanx("\n', 8, "The activation “tanx(” cannot be used.", "No es pot fer servir l'activació"),
    (HEAD + LAYER + f'activation = "x{"+x" * 200}"\n', 8, "is longer than", ""),
    (HEAD + '[network]\nkind = "layers"\nentry = "a.py:b"\n', 5, "only for kind = \"python\"", "només és per a"),
    (HEAD + '[network]\nkind = "python"\n', 3, "“entry” is missing.", "falta «entry»."),
    (HEAD + '[network]\nkind = "layers"\n[[network.layers]]\ntype = "linear"\n', 5, "“params” is missing.", ""),
    (HEAD + '[network]\nkind = "layers"\n[[network.layers]]\ntype = "normalization"\n', 5, "“params” is missing.", ""),
    (HEAD + '[network]\nkind = "layers"\n[[network.layers]]\ntype = "activation"\nparams = "a"\nactivation = "relu"\n',
     7, "has no “params”", "no té «params»"),
    (HEAD + '[network]\nkind = "layers"\n[[network.layers]]\ntype = "activation"\n', 5, "“activation” is missing.", ""),
])
def test_errors_say_the_line(text, line, en, ca):
    fails(text, line, en, ca)


@pytest.mark.parametrize("before", [
    '# task = "nope"\n',
    'description = """\ntask = "nope"\n[network]\n\\""" still inside""\\"\n"""\n',
    "description = '''\ntask = \"nope\"\n# '''\n",
    'description = """two quotes at the end"""""\n',
    'description = "a # not a comment \\" task = 1"\n',
    'inputs = [\n  "task = 1", # ]\n  \'[network]\',\n  """\n]""",\n]\n',
])
def test_the_line_is_not_taken_from_strings_comments_or_arrays(before):
    fails('name = "a"\n' + before + 'task = "nope"\n' + LAYER, before.count("\n") + 2, "“task” cannot be “nope”")


@pytest.mark.parametrize("network,line", [
    ('[ network ]\n"kind" = "layers"\n[[ "network" . \'layers\' ]]\ntype = "linear"\nparams = "a"\n"source" = "no"\n', 8),
    ('network.kind = "layers"\nnetwork . "layers" = [\n {type = "linear", params = "a"},\n # {\n'
     ' {type = "linear", params = "b", source = "no"},\n]\n', 7),
    ('network = {kind = "layers", layers = [{type = "linear", params = "a", source = "no"}]}\n', 3),
    ('[network]\nkind = "layers"\n' + '[[network.layers]]\ntype = "linear"\nparams = "a"\n' * 3 +
     '[[network.layers]]\ntype = "linear"\nparams = "a"\n\nsource = "no"\n', 18),
    ('[[network.layers]]\ntype = "linear"\nparams = "a"\nsource = "no"\n[network]\nkind = "layers"\n', 6),
    ('[network]\nkind = "layers"\n[[network.layers]]\ntype = "linear"\n"params" = "a"\n[network.layers.source]\n', 8),
    ('[network]\n"k\\u0069nd" = "nope"\n', 4),
])
def test_the_line_of_dotted_quoted_and_inline_keys(network, line):
    fails(HEAD + network, line, "source" if "source" in network else "kind")


def test_a_date_or_a_float_does_not_move_the_lines():
    fails("a = 1979-05-27 07:32:00 # x\nb = 1.5e+3\n" + HEAD, 1, "there is no key “a”")
    fails(HEAD + "a = 1979-05-27 07:32:00\nb = 1.5\nc = 1\n" + LAYER, 3, "there is no key “a”")


ODD = ['a"b', "a'''b", '"""', "back\\slash \\n", "línia\nnova\r\n", "\t\b\f", "\x00\x01\x1f\x7f", "ñ 漢 😀", "# no", "[x]", " ", "\ufeff"]


@pytest.mark.parametrize("odd", ODD)
def test_any_text_is_written_and_read_back(odd):
    layer = LayerCard(type="linear", params=odd, activation="relu", source="user")
    card = Card(name=odd, task="other", description=odd, inputs=[odd, ""], evaluation=odd,
                network=Network(kind="python", entry=odd, layers=[layer]))
    assert read(write(card)) == card


def test_random_texts_are_written_and_read_back():
    rng = random.Random(0)
    letters = [chr(i) for i in range(128)] + list("é·€\u2028\u0085\U0001F600")
    for _ in range(200):
        text = "".join(rng.choices(letters, k=rng.randint(1, 40)))
        card = Card(name=text, task="other", description=text[::-1], network=Network(kind="layers"))
        assert read(write(card)) == card
        assert tomllib.loads(write(card))["name"] == text


def test_an_unknown_network_and_every_type_of_layer():
    types = ("linear", "convolution", "embedding", "normalization", "other")
    card = Card(name="x", task="other", network=Network(
        kind="unknown", layers=[LayerCard(type=t, params=t, source="recognised") for t in types]))
    assert read(write(card)) == card and from_dict(to_dict(card)) == card


@pytest.mark.parametrize("odd", ODD)
def test_a_card_as_json_is_the_same(odd):
    card = Card(name=odd, task="other", description=odd, inputs=[odd, ""], evaluation=odd, network=Network(
        kind="python", entry=odd, layers=[LayerCard(type="linear", params=odd, source="user"), LayerCard(type="dropout")]))
    assert from_dict(json.loads(json.dumps(to_dict(card)))) == card


@pytest.mark.parametrize("change,en,ca", [
    (lambda d: d.update(task="x"), "Card: “task” cannot be “x”", "Fitxa: «task»"),
    (lambda d: d.update(nmae=1), "Card: there is no key “nmae”. Did you mean “name”?", "Fitxa: "),
    (lambda d: d.update(name=""), "Card: “name” is missing.", "falta «name»"),
    (lambda d: d.update(network=1), "“network” must be a table", "una taula"),
    (lambda d: d["network"].update(layers=[1]), "a list of tables", ""),
    (lambda d: d["network"]["layers"][1].update(type="conv"), "Layer 2 (b): “type” cannot be “conv”", "Capa 2 (b): «type»"),
    (lambda d: d["network"]["layers"][1].update(activation="tanx("), "Layer 2 (b): The activation", "Capa 2 (b): "),
    (lambda d: d["network"]["layers"][0].pop("params"), "Layer 1: “params” is missing.", "Capa 1: falta «params»"),
    (lambda d: d["network"]["layers"][0].update(params=3), "Layer 1: “params” must be a text.", ""),
])
def test_errors_of_a_card_as_json_name_the_layer_and_key(change, en, ca):
    data = to_dict(Card(name="x", task="other", network=Network(
        kind="layers", layers=[LayerCard(type="linear", params="a"), LayerCard(type="linear", params="b")])))
    change(data)
    with pytest.raises(Problem) as e:
        from_dict(data)
    assert en in e.value.en and ca in e.value.ca and e.value.status == 422, (e.value.en, e.value.ca)


def test_a_card_that_is_no_table():
    with pytest.raises(Problem):
        from_dict([])


NEW = HEAD + 'evaluation = "fdd"\n[network]\nkind = "python"\nentry = "network.py:build"\nshape = [52]\n' \
             'python = "C:/envs/x/python.exe"\n[known]\nmetric = "error"\nvalue = 0.0123\n'


def test_the_shape_the_interpreter_and_a_known_figure():
    card = read(NEW)
    assert (card.network.shape, card.network.python) == ([52], "C:/envs/x/python.exe")
    assert card.known == Known(metric="error", value=0.0123, split="val", tolerance=0.01)
    assert read(write(card)) == card and from_dict(json.loads(json.dumps(to_dict(card)))) == card
    other = read(NEW + 'split = "test"\ntolerance = 0\n')
    assert other.known == Known(metric="error", value=0.0123, split="test", tolerance=0.0) and read(write(other)) == other
    huge = read(NEW.replace("0.0123", "3"))
    assert huge.known.value == 3.0 and read(write(huge)) == huge


def test_a_card_without_the_new_keys_is_written_as_before():
    card = Card(name="x", task="other", network=Network(kind="layers", layers=[LayerCard(type="dropout")]))
    assert write(card) == 'name = "x"\ntask = "other"\n\n[network]\nkind = "layers"\n\n[[network.layers]]\ntype = "dropout"\n'
    assert from_dict(to_dict(card)) == card and to_dict(card)["known"] is None


@pytest.mark.parametrize("change,line,en,ca", [
    (("shape = [52]", "shape = [0]"), 7, "“shape” must be a list of positive whole numbers", "enters positius"),
    (("shape = [52]", "shape = [true]"), 7, "“shape” must be", ""),
    (("shape = [52]", "shape = 52"), 7, "“shape” must be", ""),
    (('python = "C:/envs/x/python.exe"', "python = 3"), 8, "“python” must be a text", ""),
    (('metric = "error"\n', ""), 9, "“metric” is missing.", "falta «metric»"),
    (("value = 0.0123\n", ""), 9, "“value” is missing.", "falta «value»"),
    (("value = 0.0123", "value = nan"), 11, "“value” must be a finite number", "nombre finit"),
    (("value = 0.0123", "value = 1" + "0" * 400), 11, "“value” must be a finite number", ""),
    (("value = 0.0123", 'value = 1\nsplit = "train"'), 12, "“split” cannot be “train”", ""),
    (("value = 0.0123", "value = 1\ntolerance = -1"), 12, "“tolerance” cannot be negative", "negativa"),
    (("value = 0.0123", "value = 1\ntolerence = 1"), 12, "Did you mean “tolerance”?", ""),
])
def test_errors_of_the_new_keys(change, line, en, ca):
    fails(NEW.replace(*change), line, en, ca)
