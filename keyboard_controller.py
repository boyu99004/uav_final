import pygame
from dataclasses import dataclass

import config


@dataclass
class KeyboardCommand:

    lr: int = 0
    fb: int = 0
    ud: int = 0
    yaw: int = 0

    takeoff: bool = False
    land: bool = False
    hover: bool = False

    manual: bool = False
    return_home: bool = False
    resume: bool = False

    exit_requested: bool = False
    focused: bool = False


class KeyboardController:

    def __init__(self):

        self.initialized = False
        self.screen = None
        self.font = None

        self.width = 640
        self.height = 400

    def start(self):

        if self.initialized:
            return True

        try:

            pygame.init()

            self.screen = pygame.display.set_mode(
                (self.width, self.height)
            )

            pygame.display.set_caption(
                "UAV Keyboard Controller"
            )

            self.font = pygame.font.SysFont(
                "Arial", 20
            )

            self.initialized = True

            print("Keyboard controller started.")

            return True

        except Exception as e:

            print(f"Keyboard error: {e}")

            pygame.quit()

            return False

    def read(self):

        command = KeyboardCommand()

        if not self.initialized:
            return command

        command.focused = (
            pygame.key.get_focused()
        )

        for event in pygame.event.get():

            if event.type == pygame.QUIT:

                command.exit_requested = True

            elif event.type == pygame.KEYDOWN:

                if event.key == pygame.K_ESCAPE:

                    command.exit_requested = True

                elif event.key == pygame.K_l:

                    command.land = True

                elif event.key == pygame.K_SPACE:

                    command.hover = True

                elif command.focused:

                    if event.key == pygame.K_t:

                        command.takeoff = True

                    elif event.key == pygame.K_m:

                        command.manual = True

                    elif event.key == pygame.K_h:

                        command.return_home = True

                    elif event.key == pygame.K_r:

                        command.resume = True

        command.focused = pygame.key.get_focused()

        if not command.focused:

            command.hover = True
            command.takeoff = False
            command.resume = False

            return command

        keys = pygame.key.get_pressed()

        speed = config.MANUAL_SPEED

        vertical_speed = (
            config.MANUAL_VERTICAL_SPEED
        )

        yaw_speed = config.MANUAL_YAW_SPEED

        command.lr = speed * (
            int(keys[pygame.K_RIGHT])
            - int(keys[pygame.K_LEFT])
        )

        command.fb = speed * (
            int(keys[pygame.K_UP])
            - int(keys[pygame.K_DOWN])
        )

        command.ud = vertical_speed * (
            int(keys[pygame.K_w])
            - int(keys[pygame.K_s])
        )

        command.yaw = yaw_speed * (
            int(keys[pygame.K_d])
            - int(keys[pygame.K_a])
        )

        if keys[pygame.K_SPACE]:

            command.hover = True

        if (
            command.hover
            or command.land
            or command.exit_requested
        ):

            command.lr = 0
            command.fb = 0
            command.ud = 0
            command.yaw = 0

            command.takeoff = False
            command.resume = False
            command.return_home = False

        return command

    def draw(self, command, mode="MANUAL"):

        if not self.initialized:
            return

        self.screen.fill((25, 28, 34))

        lines = [

            "UAV KEYBOARD CONTROLLER",

            f"Mode: {mode}",

            f"Focused: {command.focused}",

            "",

            "Arrow Keys : Forward / Back / Left / Right",

            "W / S : Up / Down",

            "A / D : Rotate Left / Right",

            "T : Takeoff    L : Land",

            "SPACE : Hover    ESC : Exit",

            "M : Manual Mode",

            "H / R : Reserved",

            "",

            (
                f"RC: {command.lr}, "
                f"{command.fb}, "
                f"{command.ud}, "
                f"{command.yaw}"
            )
        ]

        for i, text in enumerate(lines):

            color = (220, 225, 230)

            if i == 0:
                color = (80, 220, 150)

            if i == 2 and not command.focused:
                color = (255, 180, 60)

            surface = self.font.render(
                text,
                True,
                color
            )

            self.screen.blit(
                surface,
                (20, 15 + i * 27)
            )

        pygame.display.flip()

    def stop(self):

        if self.initialized:

            pygame.quit()

            self.initialized = False

        print("Keyboard controller stopped.")
