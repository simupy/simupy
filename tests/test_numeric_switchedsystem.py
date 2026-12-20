import pytest
import numpy as np
import numpy.testing as npt
from simupy.block_diagram import BlockDiagram, DEFAULT_INTEGRATOR_OPTIONS
from simupy.systems import DynamicalSystem
from simupy.systems import (SwitchedSystem, need_state_equation_function_msg,
                            need_output_equation_function_msg,
                            zero_dim_output_msg, full_state_output)

max_n_condition = 4
bounds_min = -1
bounds_max = 1


def state_equation_function(t, x, u):
    return np.ones(x.shape)


def output_equation_function(t, u):
    return np.ones(u.shape)


def event_variable_equation_function(t, x):
    return x


@pytest.fixture(scope="module", params=np.arange(2, max_n_condition))
def switch_fixture(request):
    yield (((bounds_max - bounds_min)*np.sort(np.random.rand(request.param-1))
           + bounds_min),
           np.array([lambda t, x, u: cnd*np.ones(x.shape)
                     for cnd in range(request.param)]),
           np.array([lambda t, u: cnd*np.ones(u.shape)
                     for cnd in range(request.param)])
           )


def test_dim_output_0(switch_fixture):
    with pytest.raises(ValueError, match=zero_dim_output_msg):
        SwitchedSystem(
            event_variable_equation_function=event_variable_equation_function,
            event_bounds=switch_fixture[0],
            output_equations_functions=switch_fixture[2]
        )
    SwitchedSystem(
        dim_output=1,
        event_variable_equation_function=event_variable_equation_function,
        event_bounds=switch_fixture[0],
        output_equations_functions=switch_fixture[2],
    )


def test_state_equations_functions_kwarg(switch_fixture):
    with pytest.raises(ValueError, match=need_state_equation_function_msg):
        SwitchedSystem(
            dim_state=1,
            event_variable_equation_function=event_variable_equation_function,
            event_bounds=switch_fixture[0],
            output_equations_functions=switch_fixture[2]
        )
    with pytest.raises(ValueError, match="broadcast"):
        SwitchedSystem(
            dim_state=1,
            event_variable_equation_function=event_variable_equation_function,
            event_bounds=switch_fixture[0],
            state_equations_functions=np.array([
                     lambda t, x, u: cnd*np.ones(x.shape)
                     for cnd in range(switch_fixture[0].size+2)
             ]),
            output_equations_functions=switch_fixture[2]
        )
    sys = SwitchedSystem(
        dim_state=1,
        event_variable_equation_function=event_variable_equation_function,
        event_bounds=switch_fixture[0],
        state_equations_functions=switch_fixture[1],
        output_equations_functions=switch_fixture[2]
    )
    npt.assert_array_equal(sys.state_equations_functions, switch_fixture[1])
    sys = SwitchedSystem(
        dim_state=1,
        event_variable_equation_function=event_variable_equation_function,
        event_bounds=switch_fixture[0],
        state_equations_functions=state_equation_function,
        output_equations_functions=switch_fixture[2]
    )
    npt.assert_array_equal(
        sys.state_equations_functions,
        state_equation_function
    )


def test_output_equations_functions_kwarg(switch_fixture):
    with pytest.raises(ValueError, match=need_output_equation_function_msg):
        SwitchedSystem(
            dim_output=1,
            event_variable_equation_function=event_variable_equation_function,
            event_bounds=switch_fixture[0],
        )
    with pytest.raises(ValueError, match="broadcast"):
        SwitchedSystem(
            dim_output=1,
            event_variable_equation_function=event_variable_equation_function,
            event_bounds=switch_fixture[0],
            output_equations_functions=np.array([
                     lambda t, u: cnd*np.ones(u.shape)
                     for cnd in range(switch_fixture[0].size+2)
             ]),
        )
    sys = SwitchedSystem(
        dim_state=1,
        event_variable_equation_function=event_variable_equation_function,
        event_bounds=switch_fixture[0],
        state_equations_functions=switch_fixture[1],
    )
    npt.assert_array_equal(
        sys.output_equations_functions,
        full_state_output
    )

    sys = SwitchedSystem(
        dim_output=1,
        event_variable_equation_function=event_variable_equation_function,
        event_bounds=switch_fixture[0],
        output_equations_functions=switch_fixture[2]
    )
    npt.assert_array_equal(sys.output_equations_functions, switch_fixture[2])

    sys = SwitchedSystem(
        dim_output=1,
        event_variable_equation_function=event_variable_equation_function,
        event_bounds=switch_fixture[0],
        output_equations_functions=output_equation_function
    )
    npt.assert_array_equal(
        sys.output_equations_functions,
        output_equation_function
    )


def test_event_equation_function(switch_fixture):
    sys = SwitchedSystem(
        dim_output=1,
        event_variable_equation_function=event_variable_equation_function,
        event_bounds=switch_fixture[0],
        state_equations_functions=switch_fixture[1],
        output_equations_functions=switch_fixture[2],
    )

    assert sys.state_update_equation_function == full_state_output

    for x in np.linspace(bounds_min, bounds_max):
        if not np.any(np.isclose(x, switch_fixture[0])):
            assert ~np.any(np.isclose(
                sys.event_equation_function(x, x),
                0
            ))

    for zero in switch_fixture[0]:
        npt.assert_allclose(
            sys.event_equation_function(len(switch_fixture[0]), zero),
            0
        )


def test_update_equation_function(switch_fixture):
    sys = SwitchedSystem(
        dim_output=1,
        event_variable_equation_function=event_variable_equation_function,
        event_bounds=switch_fixture[0],
        state_equations_functions=switch_fixture[1],
        output_equations_functions=switch_fixture[2],
    )

    assert not hasattr(sys, 'condition_idx')
    sys.prepare_to_integrate()

    assert sys.condition_idx is None
    sys.update_equation_function(np.random.rand(1), bounds_min)
    assert sys.condition_idx == 0

    for cnd_idx, zero in enumerate(switch_fixture[0]):
        sys.update_equation_function(np.random.rand(1), zero)
        assert sys.condition_idx == cnd_idx+1

    if len(switch_fixture[0]) > 1:
        with pytest.warns(UserWarning):
            sys.update_equation_function(np.random.rand(1), bounds_min)

def test_switched_system_integrates_in_block_diagram():
    switch = SwitchedSystem(
        state_equations_functions=[
            lambda t, x: np.array([1.0]),
            lambda t, x: np.array([2.0]),
        ],
        event_variable_equation_function=lambda t, x: t,
        event_bounds=[2.0],
        dim_state=1,
        initial_condition=[0.0],
    )
    diagram = BlockDiagram(switch)

    assert diagram.num_events == 1
    result = diagram.simulate([1.0, 3.0])
    npt.assert_allclose(result.t[[0, -1]], [1.0, 3.0])
    npt.assert_allclose(result.x[-1], [3.0], atol=1e-8)
    npt.assert_allclose(result.y[-1], [3.0], atol=1e-8)


def test_switch_initialization_uses_supplied_state_and_time():
    switch = SwitchedSystem(
        state_equations_functions=lambda t, x: np.array([1.0]),
        output_equations_functions=[lambda t, x: x, lambda t, x: 2 * x],
        event_variable_equation_function=lambda t, x: t,
        event_bounds=[2.0],
        dim_state=1,
        initial_condition=[0.0],
    )
    npt.assert_array_equal(switch.prepare_to_integrate(3.0, np.array([4.0])), [8.0])
    switch.prepare_to_integrate()
    assert switch.condition_idx == 0


def test_memoryless_switch_uses_connected_input():
    feeder = DynamicalSystem(
        state_equation_function=lambda t, x: np.array([1.0]),
        dim_state=1,
        initial_condition=[-1.4],
    )
    switch = SwitchedSystem(
        output_equations_functions=[
            lambda t, u: np.array([-1.0]),
            lambda t, u: np.array([1.0]),
        ],
        event_variable_equation_function=lambda t, u: u[0],
        event_bounds=[0.0],
        dim_input=1,
        dim_output=1,
    )
    diagram = BlockDiagram(feeder, switch)
    diagram.connect(feeder, switch)
    result = diagram.simulate(
        [1.0, 3.0],
        integrator_options={**DEFAULT_INTEGRATOR_OPTIONS, "max_step": 0.1},
    )
    npt.assert_allclose(result.t[[0, -1]], [1.0, 3.0])
    npt.assert_allclose(result.x[-1], [0.6], atol=1e-10)
    npt.assert_array_equal(result.y[[0, -1], 1], [-1.0, 1.0])

def test_prepare_does_not_dispatch_event_update_to_subclass():
    class NoUpdateAtInit(SwitchedSystem):
        def update_equation_function(self, *args, **kwargs):
            pytest.fail("initialization dispatched the event update")

    switch = NoUpdateAtInit(
        state_equations_functions=lambda t, x: np.array([1.0]),
        event_variable_equation_function=lambda t, x: t,
        event_bounds=[2.0],
        dim_state=1,
        initial_condition=[0.0],
    )
    assert switch.prepare_to_integrate() is None
    assert switch.condition_idx == 0
    npt.assert_array_equal(switch.prepare_to_integrate(3.0, np.array([4.0])), [4.0])
    assert switch.condition_idx == 1


def test_switch_reinitializes_for_repeated_simulations():
    switch = SwitchedSystem(
        state_equations_functions=[
            lambda t, x: np.array([1.0]),
            lambda t, x: np.array([2.0]),
        ],
        event_variable_equation_function=lambda t, x: t,
        event_bounds=[2.0],
        dim_state=1,
        initial_condition=[0.0],
    )
    diagram = BlockDiagram(switch)

    for t0, tf, expected in [(1.0, 3.0, 3.0), (2.5, 3.0, 1.0),
                             (1.0, 1.5, 0.5), (1.0, 3.0, 3.0)]:
        result = diagram.simulate(
            [t0, tf],
            integrator_options={**DEFAULT_INTEGRATOR_OPTIONS, "max_step": 0.1},
        )
        npt.assert_allclose(result.t[[0, -1]], [t0, tf])
        npt.assert_allclose(result.x[-1], [expected], atol=1e-8)
