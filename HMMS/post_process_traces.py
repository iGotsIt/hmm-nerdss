import numpy as np
import pickle
import copy


def remove_initial_zero_states(
    trace: np.ndarray, state_sequence: list, keep_first_zero: bool = True
):
    # trace and state_sequence must be lists of the same length
    assert trace.shape[1] == len(state_sequence), (
        "trace and state_sequence must be lists of the same length"
    )

    # push trace forward until we find the first non zero state, then add a zero back to the front to not affect the initial prob matrix fitted by the HMM
    filtered_state_sequence = copy.deepcopy(state_sequence)
    filtered_trace = copy.deepcopy(trace)
    last_index = 0  # index of the last zero state
    for i, state in enumerate(state_sequence):
        if state == 0:
            last_index = i
        else:
            break

    if keep_first_zero == False:
        last_index = last_index + 1

    filtered_trace = trace[:, last_index:]
    filtered_state_sequence = state_sequence[last_index:]

    return (
        filtered_trace,
        filtered_state_sequence,
        last_index,
    )


def remove_final_zero_states(trace: np.ndarray, state_sequence: list):
    # trace and state_sequence must be lists of the same length
    assert trace.shape[1] == len(state_sequence), (
        "trace and state_sequence must be lists of the same length"
    )

    # push trace backward until we find the last non zero state, then add a zero back to the end to not affect the final prob matrix fitted by the HMM
    filtered_state_sequence = copy.deepcopy(state_sequence)
    filtered_trace = copy.deepcopy(trace)
    last_index = len(state_sequence) - 1  # index of the last zero state
    for i in range(len(state_sequence) - 1, -1, -1):
        if state_sequence[i] == 0:
            last_index = i
        else:
            break
    filtered_trace = trace[
        :, : last_index + 1
    ]  # add the last predicted zero state back to the end of the trace
    filtered_state_sequence = state_sequence[
        : last_index + 1
    ]  # add the last predicted zero state back to the end of the state sequence

    return filtered_trace, filtered_state_sequence, last_index


def strip_and_rebuild_transition_matrix(traces, xis, gammas, state_sequences):
    # I think we might have to just refit the new traces to the existing model otherwise

    # gammas are of shape (n_states, n_timesteps)
    trans_num_new = np.zeros((gammas[0].shape[0], gammas[0].shape[0]))
    trans_den_new = np.zeros((gammas[0].shape[0],))

    for xi, gamma, trace, s in zip(xis, gammas, traces, state_sequences):
        # trace is of shape (n_features, n_timesteps)

        filtered_trace, filtered_state_sequence, start_index = (
            remove_initial_zero_states(trace, s)
        )

        filtered_trace, filtered_state_sequence, end_index = remove_final_zero_states(
            filtered_trace, filtered_state_sequence
        )

        ## we need to add start_index to end_index to get the correct slice of xi and gamma
        ## when we remove the initial zero states, the end_index is actaully shifted by start_index
        print(
            f"Kept states: {start_index} to {start_index + end_index} from trace of length {trace.shape[1]}"
        )
        N_kept = xi[:, :, start_index : start_index + end_index].sum(axis=2)
        D_kept = gamma[:, start_index : start_index + end_index].sum(axis=1)

        trans_num_new = trans_num_new + N_kept
        trans_den_new = trans_den_new + D_kept

    A_new = np.zeros((trans_num_new.shape[0], trans_num_new.shape[1]))

    eps = np.spacing(1.0)

    for i in range(gamma.shape[0]):
        if trans_den_new[i] < eps:
            continue
        A_new[i, :] = trans_num_new[i, :] / trans_den_new[i]
        A_new[i, :] /= A_new[i, :].sum()

    return A_new, trans_num_new


def strip_and_rebuild_initial_prob_matrix(traces, gammas, state_sequences):
    # gammas are of shape (n_states, n_timesteps)

    pi_new = np.zeros((gammas[0].shape[0],))  # initial prob matrix

    for gamma, trace, s in zip(gammas, traces, state_sequences):
        # trace is of shape (n_features, n_timesteps)

        filtered_trace, filtered_state_sequence, start_index = (
            remove_initial_zero_states(trace, s, keep_first_zero=False)
        )

        filtered_trace, filtered_state_sequence, end_index = remove_final_zero_states(
            filtered_trace, filtered_state_sequence
        )

        ## we need to add start_index to end_index to get the correct slice of xi and gamma
        ## when we remove the initial zero states, the end_index is actaully shifted by start_index
        print(
            f"Kept states: {start_index} to {start_index + end_index} from trace of length {trace.shape[1]}"
        )
        gamma_kept = gamma[:, start_index : start_index + end_index]
        pi_new += gamma_kept[:, 0]

    return pi_new / pi_new.sum()  # normalize to sum to 1


def refit_hmm_model(hmm_model, traces, state_sequences):
    hmm_model.fit(traces)
