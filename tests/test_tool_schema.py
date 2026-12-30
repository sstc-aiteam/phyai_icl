from phyai_icl.tools import schema


def test_every_tool_round_trips_through_get():
    for tool in schema.TOOLS:
        assert schema.get(tool.name) is tool


def test_tool_names_are_the_expected_six():
    names = {tool.name for tool in schema.TOOLS}
    assert names == {"move_to", "move_joints", "set_gripper", "home", "done", "give_up"}


def test_terminal_tools_are_done_and_give_up():
    terminal = {tool.name for tool in schema.TOOLS if tool.terminal}
    assert terminal == {"done", "give_up"}
    assert schema.is_terminal("done")
    assert not schema.is_terminal("move_to")


def test_openai_and_anthropic_renderers_cover_all_tools():
    expected = {tool.name for tool in schema.TOOLS}
    assert {entry["function"]["name"] for entry in schema.openai_tools()} == expected
    assert {entry["name"] for entry in schema.anthropic_tools()} == expected


def test_prompt_catalog_mentions_every_tool_name():
    text = schema.prompt_catalog()
    for tool in schema.TOOLS:
        assert tool.name in text


def test_get_unknown_tool_raises():
    import pytest

    with pytest.raises(ValueError):
        schema.get("not_a_tool")
