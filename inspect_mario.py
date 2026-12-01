import gym_super_mario_bros
from nes_py.wrappers import JoypadSpace
from gym_super_mario_bros.actions import SIMPLE_MOVEMENT
from model import MarioNetwork

# This method reads the RAM of the game and constructs a grid of the game state, Marios position, enemy position, obstacle position
def read_grid(ram):
    #Stores the enemy flags, can only be 5 enemies on the screen at once in super mario bros
    enemy_flags = ram[15:20].tolist()
    #The 256-pixel chunk in the level where Mario is
    mario_page = int(ram[109])
    #How far right is Mario inside that chunk
    mario_x_in_page = int(ram[134])
    #How far right is Mario in the whole level
    mario_position = mario_page * 256 + mario_x_in_page
    #Marios position on the screen
    mario_screen_position = int(ram[941])
    #Marios y coordinates
    mario_screen_y = int(ram[952])
    #Where the left edge of the screen is in the level
    camera_offset = mario_position - mario_screen_position

    tile_data_start = 1280
    tiles_per_row = 16
    grid = []
    first_visible_column = (mario_position - mario_screen_position) // 16
    mario_column = mario_position // 16 - first_visible_column
    page_size = 13 * tiles_per_row
    first_page = (first_visible_column // tiles_per_row) % 2
    second_page = 1 - first_page
    column_in_page = first_visible_column % tiles_per_row

    for row_number in range(13):
        row_offset = row_number * tiles_per_row
        row_start = tile_data_start + first_page * page_size + row_offset
        second_start = tile_data_start + second_page * page_size + row_offset
        
        
        first_row = ram[row_start : row_start + tiles_per_row].tolist()
        second_row = ram[second_start : second_start + tiles_per_row].tolist()

        row = first_row[column_in_page:] + second_row[:column_in_page]
        for i in range(len(row)):
            if row[i] != 0:
                row[i] = 1
        grid.append(row)
        
    mario_row = (mario_screen_y + 16 - 32) // 16
    # Only mark Mario's tile if he's inside the grid.
    if 0 <= mario_row < len(grid) and 0 <= mario_column < tiles_per_row:
        grid[mario_row][mario_column] = 2

    for slot in range(len(enemy_flags)):
        if enemy_flags[slot] != 1:
            continue

        enemy_level_x = int(ram[110 + slot]) * 256 + int(ram[135 + slot])
        enemy_y = int(ram[207 + slot])
        enemy_screen_x = enemy_level_x - camera_offset

        enemy_column = enemy_level_x // 16 - first_visible_column
        enemy_row = (enemy_y + 8 - 32) // 16

        if 0 <= enemy_screen_x < 256:
            if 0 <= enemy_row < len(grid) and 0 <= enemy_column < tiles_per_row:
                grid[enemy_row][enemy_column] = -1
    return grid, mario_row, mario_column

def center_grid(grid, mario_row, mario_column):
    centered_grid = []
    for row in range(mario_row - 6, mario_row +7):
        centered_row = []
        for column in range(mario_column - 6, mario_column + 7):
            if 0 <= row < len(grid) and 0 <= column < len(grid[0]):
                centered_row.append(grid[row][column])
            else:
                centered_row.append(0)
        centered_grid.append(centered_row)
    return centered_grid

if __name__ == "__main__":
    game = gym_super_mario_bros.make('SuperMarioBros-v0')
    #game.step(0) no operation
    #game.step(1) right
    #game.step(2) right + a, moves right and jumps
    #game.step(3) right + b, runs right
    #game.step(4) right + a + b, rung right and jumps
    #game.step(5) a, jumps
    #game.step(6) left
    game = JoypadSpace(game, SIMPLE_MOVEMENT)
    game.reset()
    print("Mario started from Python")
    action = 1
    print("Buttons:", SIMPLE_MOVEMENT[action])


    model = MarioNetwork()

    ram = game.unwrapped.ram
    start_x = int(ram[109]) * 256 + int(ram[134])
    farthest_x = start_x
    for i in range(120):
        grid, mario_row, mario_column = read_grid(game.unwrapped.ram)
        centered_grid = center_grid(grid, mario_row, mario_column)


        inputs = []

        for row in centered_grid:
            for tile in row:
                inputs.append(tile)
                
        if i == 0:
            print("Network input shape:", len(inputs))
            print("Center tile:", centered_grid[6][6])       

        scores = model.forward(inputs)
        best_score = max(scores)
        chosen_action = scores.index(best_score)
        
        next_step = game.step(chosen_action)
        step_info = next_step[-1]
        
        farthest_x = max(farthest_x, step_info["x_pos"])
        print(i + 1, SIMPLE_MOVEMENT[chosen_action], step_info["x_pos"])

        if step_info["death"]:
            break

    print("After network action:", step_info["x_pos"])
    print("Chosen buttons:", SIMPLE_MOVEMENT[chosen_action])
    print("Fitness:", farthest_x - start_x)

    for row in centered_grid:
        print(row)

    game.close()



