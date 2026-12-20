import pytest

from beam_reaction import (
    BeamInput,
    BeamInputError,
    DistributedLoad,
    PointLoad,
    calculate_reactions,
)


def make_beam(
    span=10.0,
    points=None,
    distributed=None,
    force_unit="kN",
    length_unit="m",
):
    return BeamInput(
        span=span,
        point_loads=points or [],
        distributed_loads=distributed or [],
        force_unit=force_unit,
        length_unit=length_unit,
    )


def test_central_point_load():
    result = calculate_reactions(
        make_beam(points=[PointLoad(position=5, magnitude=100)])
    )
    assert result.reaction_a == pytest.approx(50)
    assert result.reaction_b == pytest.approx(50)
    assert result.as_dict()["equilibrium"]["passed"] is True


def test_eccentric_point_load():
    result = calculate_reactions(
        make_beam(points=[PointLoad(position=2, magnitude=100)])
    )
    assert result.reaction_a == pytest.approx(80)
    assert result.reaction_b == pytest.approx(20)


def test_two_point_loads():
    result = calculate_reactions(
        make_beam(
            points=[
                PointLoad(position=2, magnitude=100),
                PointLoad(position=8, magnitude=50),
            ]
        )
    )
    assert result.reaction_a == pytest.approx(90)
    assert result.reaction_b == pytest.approx(60)


def test_full_span_distributed_load():
    result = calculate_reactions(
        make_beam(distributed=[DistributedLoad(start=0, end=10, intensity=20)])
    )
    assert result.reaction_a == pytest.approx(100)
    assert result.reaction_b == pytest.approx(100)


def test_partial_distributed_load():
    result = calculate_reactions(
        make_beam(distributed=[DistributedLoad(start=2, end=6, intensity=30)])
    )
    assert result.reaction_a == pytest.approx(72)
    assert result.reaction_b == pytest.approx(48)


def test_combined_point_and_distributed_loads():
    result = calculate_reactions(
        make_beam(
            span=8,
            points=[PointLoad(position=2, magnitude=80)],
            distributed=[DistributedLoad(start=0, end=8, intensity=10)],
        )
    )
    assert result.reaction_a == pytest.approx(100)
    assert result.reaction_b == pytest.approx(60)


def test_point_load_at_support_a():
    result = calculate_reactions(
        make_beam(points=[PointLoad(position=0, magnitude=50)])
    )
    assert result.reaction_a == pytest.approx(50)
    assert result.reaction_b == pytest.approx(0)


def test_point_load_at_support_b():
    result = calculate_reactions(
        make_beam(points=[PointLoad(position=10, magnitude=50)])
    )
    assert result.reaction_a == pytest.approx(0)
    assert result.reaction_b == pytest.approx(50)


def test_upward_point_load():
    result = calculate_reactions(
        make_beam(span=8, points=[PointLoad(position=4, magnitude=-40)])
    )
    assert result.reaction_a == pytest.approx(-20)
    assert result.reaction_b == pytest.approx(-20)


def test_no_loads():
    result = calculate_reactions(make_beam())
    assert result.reaction_a == pytest.approx(0)
    assert result.reaction_b == pytest.approx(0)
    assert result.as_dict()["equilibrium"]["passed"] is True


def test_multiple_distributed_loads():
    result = calculate_reactions(
        make_beam(
            span=12,
            distributed=[
                DistributedLoad(start=0, end=4, intensity=10),
                DistributedLoad(start=8, end=12, intensity=20),
            ],
        )
    )
    assert result.reaction_a == pytest.approx(46.6666666667)
    assert result.reaction_b == pytest.approx(73.3333333333)


def test_units_are_preserved():
    result = calculate_reactions(
        make_beam(
            span=20,
            points=[PointLoad(position=10, magnitude=1000)],
            force_unit="lb",
            length_unit="ft",
        )
    )
    assert result.reaction_a == pytest.approx(500)
    assert result.reaction_b == pytest.approx(500)
    assert result.force_unit == "lb"
    assert result.length_unit == "ft"


def test_upward_distributed_load():
    result = calculate_reactions(
        make_beam(distributed=[DistributedLoad(start=0, end=10, intensity=-20)])
    )
    assert result.reaction_a == pytest.approx(-100)
    assert result.reaction_b == pytest.approx(-100)


def test_zero_span_rejected():
    with pytest.raises(BeamInputError, match="Span must be greater than zero"):
        calculate_reactions(make_beam(span=0))


def test_negative_span_rejected():
    with pytest.raises(BeamInputError, match="Span must be greater than zero"):
        calculate_reactions(make_beam(span=-1))


def test_point_load_outside_span_rejected():
    with pytest.raises(BeamInputError, match="Point load 1 position"):
        calculate_reactions(
            make_beam(points=[PointLoad(position=11, magnitude=100)])
        )


def test_distributed_load_outside_span_rejected():
    with pytest.raises(BeamInputError, match="Distributed load 1"):
        calculate_reactions(
            make_beam(distributed=[DistributedLoad(start=8, end=12, intensity=10)])
        )


def test_zero_length_distributed_load_rejected():
    with pytest.raises(BeamInputError, match="Distributed load 1"):
        calculate_reactions(
            make_beam(distributed=[DistributedLoad(start=2, end=2, intensity=10)])
        )


def test_blank_units_rejected():
    with pytest.raises(BeamInputError, match="Units must not be blank"):
        calculate_reactions(make_beam(force_unit=" "))


def test_non_finite_load_rejected():
    with pytest.raises(BeamInputError, match="magnitude must be finite"):
        calculate_reactions(
            make_beam(points=[PointLoad(position=5, magnitude=float("nan"))])
        )
