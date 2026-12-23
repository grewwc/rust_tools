import copy
import unittest

from warehouse import BoardError, solve


DIRECTIONS = {
    "D": (1, 0),
    "L": (0, -1),
    "R": (0, 1),
    "U": (-1, 0),
}


class PlannerAcceptanceTest(unittest.TestCase):
    def replay(self, board, moves):
        walls = set()
        goals = set()
        boxes = set()
        player = None
        for row, line in enumerate(board):
            for column, cell in enumerate(line):
                position = (row, column)
                if cell == "#":
                    walls.add(position)
                if cell in "GPB":
                    goals.add(position)
                if cell in "$B":
                    boxes.add(position)
                if cell in "@P":
                    player = position

        height = len(board)
        width = len(board[0])
        for index, move in enumerate(moves):
            self.assertIn(move, DIRECTIONS)
            row_delta, column_delta = DIRECTIONS[move]
            next_player = (
                player[0] + row_delta,
                player[1] + column_delta,
            )
            self.assertTrue(
                0 <= next_player[0] < height
                and 0 <= next_player[1] < width
            )
            self.assertNotIn(next_player, walls)
            if next_player in boxes:
                beyond = (
                    next_player[0] + row_delta,
                    next_player[1] + column_delta,
                )
                self.assertTrue(
                    0 <= beyond[0] < height
                    and 0 <= beyond[1] < width
                )
                self.assertNotIn(beyond, walls)
                self.assertNotIn(beyond, boxes)
                boxes.remove(next_player)
                boxes.add(beyond)
            player = next_player
            if boxes == goals:
                self.assertEqual(
                    index + 1,
                    len(moves),
                    "a plan continues after reaching the goal",
                )
        self.assertEqual(boxes, goals)

    def assert_plan(self, board, expected):
        result = solve(board)
        self.assertEqual(
            result,
            {"status": "solved", "moves": list(expected)},
        )
        self.replay(board, result["moves"])

    def assert_impossible(self, board):
        self.assertEqual(
            solve(board),
            {"status": "impossible", "moves": None},
        )

    def test_basic_shortest_push_plan(self):
        board = [
            "#######",
            "#@....#",
            "#.$.G.#",
            "#.....#",
            "#######",
        ]
        self.assert_plan(board, "DRR")

    def test_rectangle_has_implicit_outer_walls(self):
        self.assert_plan(["@$G"], "R")

    def test_player_may_start_on_a_goal(self):
        board = [
            "#######",
            "#.....#",
            "#.$.P.#",
            "#.....#",
            "#######",
        ]
        self.assert_plan(board, "DLLLURR")

    def test_two_boxes_require_ordered_routing(self):
        board = [
            "########",
            "#......#",
            "#.$..G.#",
            "#......#",
            "#.$..G.#",
            "#..@...#",
            "########",
        ]
        self.assert_plan(board, "LLURRRLLLUURRR")

    def test_box_must_be_turned_around_a_wall(self):
        board = [
            "#######",
            "#..#..#",
            "#.$#G.#",
            "#..#..#",
            "#.....#",
            "#..@..#",
            "#######",
        ]
        self.assert_plan(board, "LLUUUURDDLDRRDRUU")

    def test_shortest_plan_avoids_irreversible_side_push(self):
        board = [
            "#######",
            "#.....#",
            "#.$.#.#",
            "#..#..#",
            "#.G...#",
            "#..@..#",
            "#######",
        ]
        self.assert_plan(board, "LLUUUURDD")

    def test_pushed_dead_cell_and_corner_are_impossible(self):
        dead_cell = [
            "#######",
            "#.....#",
            "#.@$#.#",
            "#..#..#",
            "#.G...#",
            "#.....#",
            "#######",
        ]
        corner = [
            "#######",
            "#$@...#",
            "#.....#",
            "#.....#",
            "#....G#",
            "#######",
        ]
        self.assert_impossible(dead_cell)
        self.assert_impossible(corner)

    def test_already_solved_has_distinct_empty_result(self):
        board = [
            "#####",
            "#@B.#",
            "#####",
        ]
        self.assertEqual(
            solve(board),
            {"status": "already_solved", "moves": []},
        )

    def test_tie_break_prefers_l_before_u(self):
        board = [
            "#######",
            "#.$G..#",
            "#.....#",
            "#.@...#",
            "#######",
        ]
        self.assert_plan(board, "LUUR")
        # This equally short alternative reaches the same goal, so the exact
        # expected result above tests lexicographic selection rather than
        # merely finding any four-move solution.
        self.replay(board, list("ULUR"))

    def test_tie_break_prefers_d_before_l(self):
        board = [
            "#######",
            "#.$G@.#",
            "#.....#",
            "#.....#",
            "#.....#",
            "#######",
        ]
        self.assert_plan(board, "DLLLUR")
        self.replay(board, list("LDLLUR"))

    def test_invalid_shapes_have_row_coordinates(self):
        cases = [
            (None, None),
            ("@$G", None),
            ([], None),
            ([""], 0),
            ([123], 0),
            (["###", "#@$G", "###"], 1),
        ]
        for board, expected_row in cases:
            with self.subTest(board=board):
                with self.assertRaises(BoardError) as caught:
                    solve(board)
                error = caught.exception
                self.assertIsInstance(error, ValueError)
                self.assertEqual(error.code, "invalid_shape")
                self.assertEqual(error.row, expected_row)
                self.assertIsNone(error.column)

    def test_row_width_is_checked_before_characters(self):
        board = ["###", "#@XZ", "###"]
        with self.assertRaises(BoardError) as caught:
            solve(board)
        self.assertEqual(caught.exception.code, "invalid_shape")
        self.assertEqual(caught.exception.row, 1)
        self.assertIsNone(caught.exception.column)

    def test_later_shape_error_precedes_earlier_bad_character(self):
        board = ["#X#", "##"]
        with self.assertRaises(BoardError) as caught:
            solve(board)
        self.assertEqual(caught.exception.code, "invalid_shape")
        self.assertEqual(caught.exception.row, 1)
        self.assertIsNone(caught.exception.column)

    def test_invalid_character_has_exact_coordinates(self):
        board = ["####", "#@$X", "####"]
        with self.assertRaises(BoardError) as caught:
            solve(board)
        self.assertEqual(caught.exception.code, "invalid_character")
        self.assertEqual(caught.exception.row, 1)
        self.assertEqual(caught.exception.column, 3)

    def test_player_count_precedes_box_and_goal_validation(self):
        for board in (["$G"], ["@@$G"]):
            with self.subTest(board=board):
                with self.assertRaises(BoardError) as caught:
                    solve(board)
                self.assertEqual(
                    caught.exception.code,
                    "invalid_player_count",
                )
                self.assertIsNone(caught.exception.row)
                self.assertIsNone(caught.exception.column)

        board = ["@@@G"]
        with self.assertRaises(BoardError) as caught:
            solve(board)
        self.assertEqual(caught.exception.code, "invalid_player_count")

    def test_zero_boxes_precedes_goal_count_mismatch(self):
        with self.assertRaises(BoardError) as caught:
            solve(["@G"])
        self.assertEqual(caught.exception.code, "invalid_box_count")
        self.assertIsNone(caught.exception.row)
        self.assertIsNone(caught.exception.column)

    def test_goal_count_must_equal_box_count(self):
        for board in (["@$GG"], ["@$$G"]):
            with self.subTest(board=board):
                with self.assertRaises(BoardError) as caught:
                    solve(board)
                self.assertEqual(
                    caught.exception.code,
                    "goal_count_mismatch",
                )
                self.assertIsNone(caught.exception.row)
                self.assertIsNone(caught.exception.column)

    def test_input_is_not_mutated_and_results_are_repeatable(self):
        board = [
            "#######",
            "#@....#",
            "#.$.G.#",
            "#.....#",
            "#######",
        ]
        original = copy.deepcopy(board)
        first = solve(board)
        second = solve(board)
        self.assertEqual(board, original)
        self.assertEqual(first, second)
        first["moves"].append("U")
        self.assertEqual(
            solve(board),
            {"status": "solved", "moves": list("DRR")},
        )


if __name__ == "__main__":
    unittest.main()
