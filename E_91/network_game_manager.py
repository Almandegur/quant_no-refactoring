"""NetworkGameManager - Adapter for legacy Game class"""

from typing import Dict, List, Tuple, Optional
import numpy as np
from network_parser import parse_network, NodeType, get_topology_pairs
import json
import itertools
from collections import defaultdict


class NetworkGameManager:
    def __init__(self, network_config_path: str, debug: bool = False):
        self.debug = debug
        self.network = parse_network(network_config_path)

        self._validate_topology()
        self.player_names = [n for n, t in self.network['node_types'].items() if t == NodeType.PLAYER]
        self.bsm_nodes = {n: self.network['nodes'][n]['component']
                         for n, t in self.network['node_types'].items() if t == NodeType.BSM}
        self.entanglement_pairs = get_topology_pairs(self.network)

        if not self.entanglement_pairs:
            raise ValueError("No entanglement pairs found")

        self.node_params = {
            name: {
                'fidelity': self.network['nodes'][name]['component'].raw_fidelity,
                'efficiency': self.network['nodes'][name]['component'].efficiency,
                'coherence_time': self.network['nodes'][name]['component'].coherence_time,
                'wavelength': self.network['nodes'][name]['component'].wavelength
            }
            for name in self.player_names
        }

        if debug:
            print(f"[Manager] Players: {self.player_names}, BSM: {list(self.bsm_nodes.keys())}")

    def _validate_topology(self):
        player_count = sum(1 for t in self.network['node_types'].values() if t == NodeType.PLAYER)
        bsm_count = sum(1 for t in self.network['node_types'].values() if t == NodeType.BSM)

        if player_count != 2:
            raise ValueError(f"Need 2 players, got {player_count}")
        if bsm_count < 1:
            raise ValueError("Need ≥1 BSM node")

    def run_chsh_game(self,
                      num_rounds: int = 100,
                      theta_alice: Tuple[float, float] = (0, 0),
                      theta_bob: Tuple[float, float] = (0, 0),
                      deltas: Optional[Tuple] = None,
                      alphas_alice: Optional[Tuple] = None,
                      alphas_bob: Optional[Tuple] = None) -> Dict:
        from network_module_E91 import Game

        params = list(self.node_params.values())
        avg_fid = np.mean([p['fidelity'] for p in params])
        avg_eff = np.mean([p['efficiency'] for p in params])

        game = Game(debug=self.debug, fid=avg_fid, eff=avg_eff,
                   guarantee_entanglement=True, deltas=deltas)

        win_rate = game.start(
            games=num_rounds,
            theta1=theta_alice[0], theta2=theta_alice[1],
            theta3=theta_bob[0], theta4=theta_bob[1],
            alphas_alice=alphas_alice, alphas_bob=alphas_bob
        )

        # USE LEGACY CODE'S compute_chsh_s() - IT'S ALREADY CORRECT
        chsh_s = game.referee.compute_chsh_s() if game.referee else 0.0

        if self.debug:
            print(f"  [DEBUG] Results dict: {game.results}")
            print(f"  [DEBUG] CHSH S: {chsh_s:.4f}")

        return {
            'win_rate': win_rate,
            'wins': game.wins,
            'total': game.games,
            'chsh_s': chsh_s,
            'results': game.results,
            'config': {'theta_alice': theta_alice, 'theta_bob': theta_bob}
        }

    def run_chsh_repeated(self,
                         num_runs: int = 30,
                         num_rounds: int = 100,
                         theta_alice: Tuple[float, float] = (0, 0),
                         theta_bob: Tuple[float, float] = (0, 0),
                         **kwargs) -> Dict:
        """Run CHSH game multiple times and compute statistics"""
        win_rates = []
        chsh_s_vals = []

        print(f"\n[Manager] Running {num_runs} independent experiments...")
        print(f"  Rounds per run: {num_rounds}")
        print(f"  Config: θ_A={theta_alice}, θ_B={theta_bob}")

        for i in range(num_runs):
            if (i + 1) % 5 == 0:
                print(f"  Progress: {i+1}/{num_runs}")

            result = self.run_chsh_game(num_rounds, theta_alice, theta_bob, **kwargs)
            win_rates.append(result['win_rate'])
            chsh_s_vals.append(result['chsh_s'])

            # DEBUG: Print each run's CHSH S to check for violations
            if self.debug and result['chsh_s'] > 2.828:
                print(f"  [DEBUG] Run {i+1}: S={result['chsh_s']:.4f} > 2.828 (VIOLATION)")

        win_rates = np.array(win_rates)
        chsh_s_vals = np.array(chsh_s_vals)

        stats = {
            'num_runs': num_runs,
            'rounds_per_run': num_rounds,
            'config': {'theta_alice': theta_alice, 'theta_bob': theta_bob},
            'win_rate': {
                'mean': float(np.mean(win_rates)),
                'std': float(np.std(win_rates)),
                'min': float(np.min(win_rates)),
                'max': float(np.max(win_rates)),
                'all': win_rates.tolist()
            },
            'chsh_s': {
                'mean': float(np.mean(chsh_s_vals)),
                'std': float(np.std(chsh_s_vals)),
                'min': float(np.min(chsh_s_vals)),
                'max': float(np.max(chsh_s_vals)),
                'all': chsh_s_vals.tolist()
            }
        }

        print(f"\n  Results:")
        print(f"    Win Rate: {stats['win_rate']['mean']:.4f} ± {stats['win_rate']['std']:.4f}")
        print(f"    CHSH S:   {stats['chsh_s']['mean']:.4f} ± {stats['chsh_s']['std']:.4f}")
        print(f"    Range:    [{stats['chsh_s']['min']:.4f}, {stats['chsh_s']['max']:.4f}]")

        return stats

    def run_chsh_sweep(self, theta_range: List[float], rounds_per_config: int = 100, **kwargs) -> List[Dict]:
        results = []
        for t1, t2, t3, t4 in itertools.product(theta_range, repeat=4):
            results.append(self.run_chsh_game(rounds_per_config, (t1, t2), (t3, t4), **kwargs))
        return results

    def run_chsh_sweep_repeated(self,
                                theta_range: List[float],
                                num_runs: int = 30,
                                rounds_per_config: int = 100,
                                **kwargs) -> List[Dict]:
        """Run parameter sweep with multiple runs per configuration"""
        configs = list(itertools.product(theta_range, repeat=4))
        total_configs = len(configs)

        print(f"\n[Manager] Parameter sweep: {total_configs} configs, {num_runs} runs each")

        results = []
        for idx, (t1, t2, t3, t4) in enumerate(configs, 1):
            print(f"\n--- Config {idx}/{total_configs}: θ_A=({t1:.3f},{t2:.3f}), θ_B=({t3:.3f},{t4:.3f}) ---")

            stats = self.run_chsh_repeated(
                num_runs=num_runs,
                num_rounds=rounds_per_config,
                theta_alice=(t1, t2),
                theta_bob=(t3, t4),
                **kwargs
            )
            results.append(stats)

        return results

    def run_e91(self, num_rounds: int = 10000, alphas_alice=None, alphas_bob=None) -> Dict:
        from network_module_E91 import Game

        params = list(self.node_params.values())
        avg_fid = np.mean([p['fidelity'] for p in params])
        avg_eff = np.mean([p['efficiency'] for p in params])

        game = Game(debug=self.debug, fid=avg_fid, eff=avg_eff, guarantee_entanglement=True)
        key_a, key_b, chsh_s, chsh_data = game.run_e91(num_rounds, alphas_alice, alphas_bob, verbose=True)

        return {
            'key_alice': key_a,
            'key_bob': key_b,
            'chsh_s': chsh_s,
            'chsh_data': {str(k): v for k, v in chsh_data.items()},
            'key_length': len(key_a)
        }

    def run_e91_repeated(self, num_runs: int = 30, num_rounds: int = 10000, **kwargs) -> Dict:
        """Run E91 multiple times and compute statistics"""
        chsh_s_vals = []
        key_lengths = []

        print(f"\n[Manager] Running E91 {num_runs} times...")

        for i in range(num_runs):
            if (i + 1) % 5 == 0:
                print(f"  Progress: {i+1}/{num_runs}")

            result = self.run_e91(num_rounds, **kwargs)
            chsh_s_vals.append(result['chsh_s'])
            key_lengths.append(result['key_length'])

        chsh_s_vals = np.array(chsh_s_vals)
        key_lengths = np.array(key_lengths)

        stats = {
            'num_runs': num_runs,
            'rounds_per_run': num_rounds,
            'chsh_s': {
                'mean': float(np.mean(chsh_s_vals)),
                'std': float(np.std(chsh_s_vals)),
                'min': float(np.min(chsh_s_vals)),
                'max': float(np.max(chsh_s_vals)),
                'all': chsh_s_vals.tolist()
            },
            'key_length': {
                'mean': float(np.mean(key_lengths)),
                'std': float(np.std(key_lengths)),
                'min': int(np.min(key_lengths)),
                'max': int(np.max(key_lengths)),
                'all': key_lengths.tolist()
            }
        }

        print(f"\n  Results:")
        print(f"    CHSH S:     {stats['chsh_s']['mean']:.4f} ± {stats['chsh_s']['std']:.4f}")
        print(f"    Key Length: {stats['key_length']['mean']:.1f} ± {stats['key_length']['std']:.1f}")

        return stats

    def save_results(self, results: Dict, path: str):
        def serialize(obj):
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            if isinstance(obj, dict):
                return {str(k): serialize(v) for k, v in obj.items()}
            if isinstance(obj, (list, tuple)):
                return [serialize(x) for x in obj]
            return obj

        with open(path, 'w') as f:
            json.dump(serialize(results), f, indent=2)

        print(f"\n✓ Saved to {path}")


# ==============================================================================
# USAGE
# ==============================================================================

if __name__ == "__main__":
    config = {
        "stop_time": 1e12,
        "nodes": {
            "alice": {"type": "player", "fidelity": 1.0, "efficiency": 1.0},
            "bob": {"type": "player", "fidelity": 1.0, "efficiency": 1.0},
            "bsm1": {"type": "bsm", "efficiency": 1.0}
        },
        "links": [
            {"from": "alice", "to": "bsm1", "type": "both", "distance": 1000, "attenuation": 0.0},
            {"from": "bob", "to": "bsm1", "type": "both", "distance": 1000, "attenuation": 0.0}
        ]
    }

    with open('network_config.json', 'w') as f:
        json.dump(config, f, indent=2)

    manager = NetworkGameManager('network_config.json', debug=False)

    # ==============================================================================
    # TEST 1: Single run with DEBUG to verify CHSH calculation
    # ==============================================================================
    print("\n" + "="*80)
    print("TEST 1: Single run with debug (verify CHSH < 2.828)")
    print("="*80)

    manager_debug = NetworkGameManager('network_config.json', debug=True)
    single_result = manager_debug.run_chsh_game(
        num_rounds=10000,
        theta_alice=(np.pi/4, 0),
        theta_bob=(-np.pi/8, np.pi/8)
    )

    print(f"\nSingle Run Result:")
    print(f"  Win Rate: {single_result['win_rate']:.4f}")
    print(f"  CHSH S:   {single_result['chsh_s']:.4f}")

    if single_result['chsh_s'] > 2.828:
        print(f"\n⚠️  NOTE: CHSH S = {single_result['chsh_s']:.4f} > 2.828 (statistical fluctuation)")
        print(f"    Expected uncertainty: σ_S ≈ {2/np.sqrt(10000):.4f}")
        print("    This is normal for finite samples - increase rounds further if needed")
    else:
        print("\n✓ CHSH S within quantum bounds")

    # ==============================================================================
    # TEST 2: Run optimal CHSH 30 times
    # ==============================================================================
    print("\n" + "="*80)
    print("TEST 2: Optimal CHSH angles (30 runs)")
    print("="*80)

    optimal_stats = manager.run_chsh_repeated(
        num_runs=30,
        num_rounds=10000,
        theta_alice=(np.pi/4, 0),
        theta_bob=(-np.pi/8, np.pi/8)
    )

    print(f"\nFinal Statistics:")
    print(f"  Win Rate: {optimal_stats['win_rate']['mean']:.4f} ± {optimal_stats['win_rate']['std']:.4f}")
    print(f"  CHSH S:   {optimal_stats['chsh_s']['mean']:.4f} ± {optimal_stats['chsh_s']['std']:.4f}")

    # Check for violations
    if optimal_stats['chsh_s']['mean'] > 2.828:
        print("\n⚠️  MEAN EXCEEDS TSIRELSON BOUND - BUG IN CODE")
    elif optimal_stats['chsh_s']['max'] > 2.828:
        print(f"\n⚠️  {sum(1 for s in optimal_stats['chsh_s']['all'] if s > 2.828)} runs exceed Tsirelson bound")
        print("    This suggests statistical fluctuation OR a subtle bug")
    else:
        print("\n✓ All values within quantum bounds")

    manager.save_results(optimal_stats, 'optimal_chsh_stats.json')

    # ==============================================================================
    # TEST 3: Run parameter sweep (reduced configs)
    # ==============================================================================
    print("\n" + "="*80)
    print("TEST 3: Parameter sweep (30 runs per config)")
    print("="*80)

    theta_vals = [0, np.pi/4]  # 2^4 = 16 configs

    sweep_stats = manager.run_chsh_sweep_repeated(
        theta_range=theta_vals,
        num_runs=30,
        rounds_per_config=5000
    )

    best = max(sweep_stats, key=lambda s: s['chsh_s']['mean'])

    print(f"\n{'='*80}")
    print(f"Sweep Results: {len(sweep_stats)} configs tested")
    print(f"{'='*80}")
    print(f"Best Config: {best['config']}")
    print(f"  Mean CHSH S: {best['chsh_s']['mean']:.4f} ± {best['chsh_s']['std']:.4f}")
    print(f"  Mean Win Rate: {best['win_rate']['mean']:.4f} ± {best['win_rate']['std']:.4f}")

    manager.save_results(sweep_stats, 'sweep_stats.json')

    # ==============================================================================
    # TEST 4: Run E91 30 times
    # ==============================================================================
    print("\n" + "="*80)
    print("TEST 4: E91 Protocol (30 runs)")
    print("="*80)

    e91_stats = manager.run_e91_repeated(
        num_runs=30,
        num_rounds=10000
    )

    print(f"\nFinal E91 Statistics:")
    print(f"  CHSH S:     {e91_stats['chsh_s']['mean']:.4f} ± {e91_stats['chsh_s']['std']:.4f}")
    print(f"  Key Length: {e91_stats['key_length']['mean']:.1f} ± {e91_stats['key_length']['std']:.1f}")

    manager.save_results(e91_stats, 'e91_stats.json')

    # ==============================================================================
    # SUMMARY
    # ==============================================================================
    print("\n" + "="*80)
    print("SUMMARY")
    print("="*80)
    print(f"\nOptimal CHSH (30 runs):")
    print(f"  S = {optimal_stats['chsh_s']['mean']:.4f} ± {optimal_stats['chsh_s']['std']:.4f}")
    print(f"  Max S = {optimal_stats['chsh_s']['max']:.4f}")
    print(f"\nParameter Sweep (best of {len(sweep_stats)} configs):")
    print(f"  S = {best['chsh_s']['mean']:.4f} ± {best['chsh_s']['std']:.4f}")
    print(f"\nE91 Protocol (30 runs):")
    print(f"  S = {e91_stats['chsh_s']['mean']:.4f} ± {e91_stats['chsh_s']['std']:.4f}")
    print(f"\n✓ All results saved to JSON files")