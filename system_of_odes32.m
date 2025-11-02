% This defines the payoff matrices for defender (D) and attacker (A)
D = [0 -2 -2;
    -1 2 -3;
    -2 1 2];  % payoffs for the defender (rows)
A = [-1 0 0;
    2 -2 -2;
    1 3 -3];  % payoffs for the attacker (columns)

% Learning parameter λ for gradual updates
lambda = 0.3;  % Adjusted learning rate for smoother updates

% This stage sets the attacker and defender strategies as equal, to give a equal base start
q = [1/3; 1/3; 1/3]; % Defender's strategy
p = [1/3; 1/3; 1/3]; % Attacker's strategy


num_strategies = length(p);


t_final = 500;
tspan = [0 t_final];  % Time span for the ODE solver

% Initial conditions: [defender probabilities; attacker probabilities]
initial_conditions = [q; p];

% This will solve the ODE system using ode45, which will compute both updates simultaneously
[t, p_q_solution] = ode45(@(t, p_q) system_of_odes(t, p_q, A, D, lambda, num_strategies), tspan, initial_conditions);

% This extracts the defender and attacker probabilities over time
q_history = p_q_solution(:, 1:num_strategies);  % Defenders' probabilities
p_history = p_q_solution(:, num_strategies+1:end);  % Attackers' probabilities

% This normalizes the probabilities after the final update to ensure they sum to 1
final_q = q_history(end, :);
final_p = p_history(end, :);
final_q = final_q / sum(final_q);
final_p = final_p / sum(final_p);

% This will display the final probabilities
fprintf('Final defender probabilities (q):\n');
disp(final_q);
fprintf('Final attacker probabilities (p):\n');
disp(final_p);

% This'll plot the results: Attackers' and Defenders' probabilities over time
figure;
subplot(2, 1, 1);
plot(t, p_history(:, 1), 'r', 'DisplayName', 'p1');
hold on;
plot(t, p_history(:, 2), 'g', 'DisplayName', 'p2');
plot(t, p_history(:, 3), 'b', 'DisplayName', 'p3');
xlabel('Time');
ylabel('Attacker Probabilities');
title('Evolution of Attacker Probabilities');
legend show;
grid on;

subplot(2, 1, 2);
plot(t, q_history(:, 1), 'r', 'DisplayName', 'q1');
hold on;
plot(t, q_history(:, 2), 'g', 'DisplayName', 'q2');
plot(t, q_history(:, 3), 'b', 'DisplayName', 'q3');
xlabel('Time');
ylabel('Defender Probabilities');
title('Evolution of Defender Probabilities');
legend show;
grid on;

% This defines the ODE system for simultaneous updates
function dpq_dt = system_of_odes(t, p_q, A, D, lambda, num_strategies)
    % This extracts defender (q) and attacker (p) probabilities from the combined vector
    p = p_q(1:num_strategies);  % Update order: Defender first, then Attacker
    q = p_q(num_strategies+1:end);  %

    % This calculatse the expected payoffs for the attacker (Aq) and defender (Dp)
    Aq = A * q;  % Attacker's expected payoff
    Dp = D * p;  % Defender's expected payoff

    % This calculates the average payoffs
    avg_payoff_A = p' * A * q;  % Average payoff for attacker
    avg_payoff_D = q' * D * p;  % Average payoff for defender

    % This calculates the maximum payoffs for each player
    max_payoff_A = max(Aq);
    max_payoff_D = max(Dp);

    % (Adjusting for defender favor: increase the defender's influence)
    dot_q = lambda * p .* (Dp - avg_payoff_D) ./ (1 - lambda * (max_payoff_D - avg_payoff_D));
    % (Multiply by a factor to ensure defender's rate of change is more dominant)
    dot_q = dot_q * 2;

    % This calculates the attacker's update
    dot_p = lambda * q .* (Aq - avg_payoff_A) ./ (1 - lambda * (max_payoff_A - avg_payoff_A));

    % This retursn the derivatives for attacker and defender strategies
    dpq_dt = [dot_q; dot_p];  % Defender is updated first
end
