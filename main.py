import tkinter as tk
from tkinter import messagebox, ttk
import itertools
import numpy as np
import pandas as pd
from scipy.optimize import linprog
import hashlib  

class Node:
    def __init__(self, node_id, x, y, node_type='Terminal', parent=None):
        self.id = node_id
        self.x = x
        self.y = y
        self.type = node_type  
        self.payoff = 0.0      
        self.info_set = ""     
        self.parent = parent
        self.children = []     
        
    def add_child(self, child_node, action_label="Action", prob=None):
        self.children.append({'node': child_node, 'action': action_label, 'prob': prob})

class GameSolver:
    def __init__(self, root_node):
        self.root = root_node
        self.log = []

    def get_info_sets(self, player_type):
        info_sets = {}
        stack = [self.root]
        while stack:
            curr = stack.pop()
            if curr.type == player_type:
                i_id = curr.info_set if curr.info_set else f"Node_{curr.id}"
                actions = sorted([c['action'] for c in curr.children])
                if i_id not in info_sets:
                    info_sets[i_id] = actions
                else:
                    if info_sets[i_id] != actions:
                        raise ValueError(f"Ошибка в инф. множестве '{i_id}': разные наборы действий!")
            for child in curr.children:
                stack.append(child['node'])
        return info_sets

    def generate_strategies(self, player_type):
        info_sets = self.get_info_sets(player_type)
        if not info_sets:
            return [{'default': 'Нет ходов'}]
        ids = sorted(info_sets.keys())
        lists_of_actions = [info_sets[i_id] for i_id in ids]
        strategies = []
        for combination in itertools.product(*lists_of_actions):
            strat = {ids[i]: act for i, act in enumerate(combination)}
            strategies.append(strat)
        return strategies

    def expected_payoff(self, strat_A, strat_B, node):
        if node.type == 'Terminal':
            return node.payoff
        if node.type == 'Chance':
            val = 0
            if not node.children: return 0
            for child in node.children:
                prob = child['prob'] if child['prob'] is not None else (1.0 / len(node.children))
                val += prob * self.expected_payoff(strat_A, strat_B, child['node'])
            return val
        
        if node.type == 'A':
            i_id = node.info_set if node.info_set else f"Node_{node.id}"
            action = strat_A.get(i_id)
        elif node.type == 'B':
            i_id = node.info_set if node.info_set else f"Node_{node.id}"
            action = strat_B.get(i_id)
        
        next_node = None
        if action:
            for child in node.children:
                if child['action'] == action:
                    next_node = child['node']
                    break
        
        if next_node:
            return self.expected_payoff(strat_A, strat_B, next_node)
        return 0

    def solve(self):
        self.log = []
        try:
            active_A = len(self.get_info_sets('A')) > 0
            active_B = len(self.get_info_sets('B')) > 0
            strats_A = self.generate_strategies('A')
            strats_B = self.generate_strategies('B')
        except ValueError as e:
            return str(e)

        if active_A: self.log.append(f"Количество стратегий A: {len(strats_A)}")
        else: self.log.append("Игрок A не принимает решений.")

        if active_B: self.log.append(f"Количество стратегий B: {len(strats_B)}")
        else: self.log.append("Игрок B не принимает решений.")

        matrix = np.zeros((len(strats_A), len(strats_B)))
        for r, sA in enumerate(strats_A):
            for c, sB in enumerate(strats_B):
                matrix[r, c] = self.expected_payoff(sA, sB, self.root)
        
        rows = [str(s) for s in strats_A] if active_A else ["-"]
        cols = [str(s) for s in strats_B] if active_B else ["-"]
        df = pd.DataFrame(matrix, index=rows, columns=cols)
        self.log.append("\nМатрица выигрышей:")
        self.log.append(str(df))
        
        min_row = np.min(matrix, axis=1)
        max_min = np.max(min_row)
        max_col = np.max(matrix, axis=0)
        min_max = np.min(max_col)

        self.log.append(f"\nMaxMin: {max_min}, MinMax: {min_max}")

        if np.isclose(max_min, min_max):
            self.log.append("\n>>> Седловая точка (Чистые стратегии).")
            self.log.append(f"Цена игры: {max_min}")
            best_A = np.where(min_row == max_min)[0]
            best_B = np.where(max_col == min_max)[0]
            if active_A: self.log.append(f"Опт. A: {[strats_A[i] for i in best_A]}")
            if active_B: self.log.append(f"Опт. B: {[strats_B[i] for i in best_B]}")
        else:
            self.log.append("\n>>> Смешанные стратегии ")
            
            c_A = np.zeros(len(strats_A) + 1)
            c_A[-1] = -1 
            
            A_ub_A = []
            for col in range(matrix.shape[1]):
                row = list(-matrix[:, col]) 
                row.append(1)               
                A_ub_A.append(row)
            b_ub_A = np.zeros(len(strats_B))
            
            A_eq_A = [([1] * len(strats_A)) + [0]]
            b_eq_A = [1]
            bounds_A = [(0, 1) for _ in range(len(strats_A))] + [(None, None)]
            
            res_A = linprog(c_A, A_ub=A_ub_A, b_ub=b_ub_A, A_eq=A_eq_A, b_eq=b_eq_A, bounds=bounds_A, method='highs')
            
            if res_A.success:
                self.log.append(f"Цена игры: {res_A.x[-1]:.4f}")
                if active_A:
                    self.log.append("Вероятности А:")
                    for i, p in enumerate(res_A.x[:-1]):
                        if p > 1e-4: self.log.append(f"  {strats_A[i]}: {p:.4f}")
            else:
                self.log.append("Ошибка расчета ЛП для А.")

            if active_B:
                c_B = np.zeros(len(strats_B) + 1)
                c_B[-1] = 1 

                A_ub_B = []
                for row_idx in range(matrix.shape[0]):
                    row = list(matrix[row_idx, :]) 
                    row.append(-1)                 
                    A_ub_B.append(row)
                
                b_ub_B = np.zeros(len(strats_A))
                
                A_eq_B = [([1] * len(strats_B)) + [0]]
                b_eq_B = [1]
                bounds_B = [(0, 1) for _ in range(len(strats_B))] + [(None, None)]
                
                res_B = linprog(c_B, A_ub=A_ub_B, b_ub=b_ub_B, A_eq=A_eq_B, b_eq=b_eq_B, bounds=bounds_B, method='highs')
                
                if res_B.success:
                    self.log.append("Вероятности B:")
                    for i, p in enumerate(res_B.x[:-1]):
                        if p > 1e-4: self.log.append(f"  {strats_B[i]}: {p:.4f}")
                else:
                    self.log.append("Ошибка расчета ЛП для B.")

        return "\n".join(self.log)

class GameTreeApp:
    def __init__(self, root):
        self.window = root
        self.window.title("Позиционные игры")
        self.window.geometry("1200x800")
        
        self.nodes = {} 
        self.node_counter = 0
        self.selected_node_id = None
        self.root_node_id = None
        
        self.ignore_changes = False 
        self.info_set_colors = {}
        
        self._setup_ui()
        
    def _setup_ui(self):
        tools_frame = tk.Frame(self.window, bg="#ddd", padx=5, pady=5)
        tools_frame.pack(side=tk.TOP, fill=tk.X)
        
        tk.Button(tools_frame, text="Добавить корень", command=self.add_root).pack(side=tk.LEFT, padx=5)
        tk.Button(tools_frame, text="Добавить альтернативу", command=self.add_child_node).pack(side=tk.LEFT, padx=5)
        tk.Frame(tools_frame, width=30).pack(side=tk.LEFT)
        tk.Button(tools_frame, text="РЕШИТЬ ЗАДАЧУ", command=self.solve_game, bg="#8f8", font=("Arial", 10, "bold")).pack(side=tk.LEFT, padx=5)

        main_pane = tk.PanedWindow(self.window, orient=tk.HORIZONTAL)
        main_pane.pack(fill=tk.BOTH, expand=True)
        
        self.canvas = tk.Canvas(main_pane, bg="white", width=800)
        main_pane.add(self.canvas)
        self.canvas.bind("<Button-1>", self.on_canvas_click)
        self.canvas.bind("<B1-Motion>", self.on_canvas_drag)
        
        right_panel = tk.Frame(main_pane, width=400)
        main_pane.add(right_panel)
        
        tk.Label(right_panel, text="Свойства выбранного узла", font=("Arial", 12, "bold")).pack(pady=5)
        prop_frame = tk.Frame(right_panel)
        prop_frame.pack(fill=tk.X, padx=10)
        
        tk.Label(prop_frame, text="Тип:").grid(row=0, column=0, sticky="e")
        self.type_var = tk.StringVar(value="Terminal")
        self.type_var.trace_add("write", self.on_property_change)
        ttk.Combobox(prop_frame, textvariable=self.type_var, values=["A", "B", "Chance", "Terminal"], state="readonly").grid(row=0, column=1, sticky="ew")
        
        tk.Label(prop_frame, text="Действие (вход):").grid(row=1, column=0, sticky="e")
        self.action_var = tk.StringVar()
        self.action_var.trace_add("write", self.on_property_change)
        tk.Entry(prop_frame, textvariable=self.action_var).grid(row=1, column=1, sticky="ew")

        tk.Label(prop_frame, text="Info Set ID:").grid(row=2, column=0, sticky="e")
        self.info_var = tk.StringVar()
        self.info_var.trace_add("write", self.on_property_change)
        tk.Entry(prop_frame, textvariable=self.info_var).grid(row=2, column=1, sticky="ew")
        
        tk.Label(prop_frame, text="Выигрыш:").grid(row=3, column=0, sticky="e")
        self.payoff_var = tk.StringVar()
        self.payoff_var.trace_add("write", self.on_property_change)
        tk.Entry(prop_frame, textvariable=self.payoff_var).grid(row=3, column=1, sticky="ew")

        tk.Label(prop_frame, text="Вероятность:").grid(row=4, column=0, sticky="e")
        self.prob_var = tk.StringVar()
        self.prob_var.trace_add("write", self.on_property_change)
        tk.Entry(prop_frame, textvariable=self.prob_var).grid(row=4, column=1, sticky="ew")
        
        tk.Label(right_panel, text="Решение:", font=("Arial", 12, "bold")).pack(pady=10)
        self.output_text = tk.Text(right_panel, height=20)
        self.output_text.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

    def get_info_set_color(self, info_id):
        if info_id not in self.info_set_colors:
            hash_object = hashlib.md5(info_id.encode())
            hex_hash = hash_object.hexdigest()
            r = (int(hex_hash[0:2], 16) + 255) // 2
            g = (int(hex_hash[2:4], 16) + 255) // 2
            b = (int(hex_hash[4:6], 16) + 255) // 2
            self.info_set_colors[info_id] = f"#{r:02x}{g:02x}{b:02x}"
        return self.info_set_colors[info_id]

    def draw_node(self, node):
        r = 20
        color = "#ccc"
        if node.type == 'Terminal': color = "#eeeeee"
        elif node.type == 'Chance': color = "#aaffaa"
        elif node.info_set: color = self.get_info_set_color(node.info_set)
        elif node.type == 'A': color = "#ffaaaa"
        elif node.type == 'B': color = "#aaaaff"

        outline = "black"
        width = 1
        if self.selected_node_id == node.id:
            outline = "red"
            width = 3
            
        self.canvas.create_oval(node.x-r, node.y-r, node.x+r, node.y+r, fill=color, outline=outline, width=width, tags=f"node_{node.id}")
        
        txt = node.type[0] if node.type != 'Terminal' else str(node.payoff)
        self.canvas.create_text(node.x, node.y, text=txt, tags=f"text_{node.id}", font=("Arial", 10, "bold"))
        
        if node.info_set:
            self.canvas.create_text(node.x, node.y-30, text=f"[{node.info_set}]", fill="blue", tags=f"info_{node.id}", font=("Arial", 8))

    def redraw(self):
        self.canvas.delete("all")
        for nid, node in self.nodes.items():
            for child in node.children:
                c_node = child['node']
                self.canvas.create_line(node.x, node.y, c_node.x, c_node.y, arrow=tk.LAST)
                mid_x = (node.x + c_node.x) / 2
                mid_y = (node.y + c_node.y) / 2
                label = child['action']
                if child['prob']: label += f" ({child['prob']})"
                self.canvas.create_text(mid_x, mid_y, text=label, fill="#333", font=("Arial", 8))
        for nid, node in self.nodes.items():
            self.draw_node(node)

    def add_root(self):
        if self.root_node_id is not None:
            messagebox.showerror("Ошибка", "Корень уже существует")
            return
        self.node_counter += 1
        new_node = Node(self.node_counter, 400, 50, 'A')
        self.nodes[self.node_counter] = new_node
        self.root_node_id = self.node_counter
        self.select_node(self.node_counter)
        self.redraw()

    def add_child_node(self):
        if self.selected_node_id is None: return
        parent = self.nodes[self.selected_node_id]
        if parent.type == 'Terminal':
            messagebox.showwarning("Внимание", "Терминал не имеет потомков")
            return
        self.node_counter += 1
        new_node = Node(self.node_counter, parent.x + 50, parent.y + 80, 'Terminal', parent=parent)
        self.nodes[self.node_counter] = new_node
        parent.add_child(new_node, action_label=f"M{len(parent.children)+1}")
        self.select_node(self.node_counter)
        self.redraw()

    def select_node(self, nid):
        self.ignore_changes = True 
        self.selected_node_id = nid
        node = self.nodes[nid]
        
        self.type_var.set(node.type)
        self.info_var.set(node.info_set)
        self.payoff_var.set(str(node.payoff))
        
        action_val, prob_val = "", ""
        if node.parent:
            for child in node.parent.children:
                if child['node'] == node:
                    action_val = child['action']
                    if child['prob'] is not None: prob_val = str(child['prob'])
                    break
        self.action_var.set(action_val)
        self.prob_var.set(prob_val)
        
        self.ignore_changes = False 
        self.redraw()

    def on_property_change(self, *args):
        if self.ignore_changes or self.selected_node_id is None: return
        node = self.nodes[self.selected_node_id]
        
        node.type = self.type_var.get()
        node.info_set = self.info_var.get().strip()
        try:
            val = self.payoff_var.get()
            node.payoff = float(val) if val else 0.0
        except ValueError: pass
            
        if node.parent:
            for child in node.parent.children:
                if child['node'] == node:
                    child['action'] = self.action_var.get()
                    try:
                        pval = self.prob_var.get()
                        child['prob'] = float(pval) if pval else None
                    except ValueError: child['prob'] = None
        self.redraw()

    def on_canvas_click(self, event):
        for nid, node in self.nodes.items():
            if (event.x - node.x)**2 + (event.y - node.y)**2 < 400:
                self.select_node(nid)
                return
        self.selected_node_id = None
        self.ignore_changes = True
        for var in [self.type_var, self.action_var, self.info_var, self.payoff_var, self.prob_var]:
            var.set("")
        self.ignore_changes = False
        self.redraw()

    def on_canvas_drag(self, event):
        if self.selected_node_id:
            node = self.nodes[self.selected_node_id]
            node.x = event.x
            node.y = event.y
            self.redraw()

    def solve_game(self):
        if self.root_node_id is None: return
        self.output_text.delete(1.0, tk.END)
        self.output_text.insert(tk.END, "Решение...\n")
        try:
            solver = GameSolver(self.nodes[self.root_node_id])
            result = solver.solve()
            self.output_text.insert(tk.END, result)
        except Exception as e:
            self.output_text.insert(tk.END, f"ОШИБКА: {str(e)}")

if __name__ == "__main__":
    root = tk.Tk()
    app = GameTreeApp(root)
    root.mainloop()