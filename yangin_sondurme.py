import pygame
import numpy as np
import random
import time
import os

# --- AYARLAR ---
IZGARA_BOYUTU = 5
HUCRE_SIZE = 100
GENISLIK = IZGARA_BOYUTU * HUCRE_SIZE
YUKSEKLIK = IZGARA_BOYUTU * HUCRE_SIZE

# Renkler
BEYAZ = (255, 255, 255)

# AI Parametreleri
OGRENME_HIZI = 0.2
INDIRIM_FAKTORU = 0.9
EPSILON = 0.1 # Eğitim bittikçe azalacak
BOLUM_SAYISI = 800

# Konumlar
robot_baslangic = [0, 0]
su_pos = [0, 4]
yangin_pos = [4, 4]
engeller = [[1, 1], [1, 2], [3, 2], [3, 3]]

q_table = np.zeros((IZGARA_BOYUTU * IZGARA_BOYUTU * 2, 4))

# --- GÖRSEL KURULUM ---
pygame.init()
ekran = pygame.display.set_mode((GENISLIK, YUKSEKLIK))
pygame.display.set_caption("Otonom İtfaiye Robotu Simülasyonu")

# Resimleri doğrudan yüklüyoruz
robot_img = pygame.image.load("img/robot.png").convert_alpha()
su_img = pygame.image.load("img/su.png").convert_alpha()
yangin_img = pygame.image.load("img/yangin.jpeg").convert_alpha()
engel_img = pygame.image.load("img/duvar.jpg").convert_alpha()
zemin_img = pygame.image.load("img/zemin.jpg").convert_alpha()

# Boyutlandırma
robot_img = pygame.transform.scale(robot_img, (HUCRE_SIZE, HUCRE_SIZE))
su_img = pygame.transform.scale(su_img, (HUCRE_SIZE, HUCRE_SIZE))
yangin_img = pygame.transform.scale(yangin_img, (HUCRE_SIZE, HUCRE_SIZE))
engel_img = pygame.transform.scale(engel_img, (HUCRE_SIZE, HUCRE_SIZE))
zemin_img = pygame.transform.scale(zemin_img, (HUCRE_SIZE, HUCRE_SIZE))

def get_state(pos, has_water):
    state = pos[0] * IZGARA_BOYUTU + pos[1]
    return state + 25 if has_water else state

def hareket_et(pos, action):
    y, x = pos
    if action == 0 and y > 0: y -= 1
    elif action == 1 and y < IZGARA_BOYUTU - 1: y += 1
    elif action == 2 and x > 0: x -= 1
    elif action == 3 and x < IZGARA_BOYUTU - 1: x += 1
    return [y, x]

# --- SİMÜLASYON ---
for episode in range(BOLUM_SAYISI):
    robot_pos = list(robot_baslangic)
    su_alindi = False
    bitti = False
    
    while not bitti:
        current_state = get_state(robot_pos, su_alindi)
        
        # Karar verme (Epsilon-Greedy)
        if random.uniform(0, 1) < EPSILON:
            action = random.randint(0, 3)
        else:
            action = np.argmax(q_table[current_state])
            
        next_pos = hareket_et(robot_pos, action)
        
        # --- ÖDÜL MANTIĞI (LOJİK) ---
        reward = -0.1
        if next_pos in engeller:
            reward = -20
            next_pos = robot_pos
        elif not su_alindi and next_pos == su_pos:
            reward = 100
            su_alindi = True
        elif not su_alindi and next_pos == yangin_pos:
            reward = -50
            bitti = True
        elif su_alindi and next_pos == yangin_pos:
            reward = 200
            bitti = True

        # Q-Table Güncelle
        next_state = get_state(next_pos, su_alindi)
        q_table[current_state, action] += OGRENME_HIZI * (reward + INDIRIM_FAKTORU * np.max(q_table[next_state]) - q_table[current_state, action])
        
        robot_pos = next_pos

        # --- GÖRSELLEŞTİRME ---
        for i in range(IZGARA_BOYUTU):
            for j in range(IZGARA_BOYUTU):
                ekran.blit(zemin_img, (j*HUCRE_SIZE, i*HUCRE_SIZE))

        for e in engeller:
            ekran.blit(engel_img, (e[1]*HUCRE_SIZE, e[0]*HUCRE_SIZE))
        
        if not su_alindi:
            ekran.blit(su_img, (su_pos[1]*HUCRE_SIZE, su_pos[0]*HUCRE_SIZE))
            
        ekran.blit(yangin_img, (yangin_pos[1]*HUCRE_SIZE, yangin_pos[0]*HUCRE_SIZE))

        ekran.blit(robot_img, (robot_pos[1]*HUCRE_SIZE, robot_pos[0]*HUCRE_SIZE))
        
        if su_alindi:
            pygame.draw.circle(ekran, (0, 150, 255), (robot_pos[1]*HUCRE_SIZE + 80, robot_pos[0]*HUCRE_SIZE + 20), 10)

        pygame.display.flip()
        
        if episode > BOLUM_SAYISI - 5:
            time.sleep(0.3)

    if EPSILON > 0.01:
        EPSILON *= 0.99

print("Simülasyon Tamamlandı! Robot görevini en gerçekçi şekilde öğrendi.")
pygame.quit()